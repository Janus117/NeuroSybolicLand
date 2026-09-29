# phi35_lander.py
# Class wrapper for Phi-3.5-Vision ONNX (ORT GenAI) landing with fixed safety rules.

import os
import re
import json
import tempfile
from typing import Union, List, Dict, Any, Optional

import numpy as np
from PIL import Image
import onnxruntime_genai as og  # pip install onnxruntime-genai-cuda  (or ...-genai for CPU)
import time


class Phi35Lander:
    """
    Fixed-safety-rules landing inference using Phi-3.5-Vision ONNX via ONNX Runtime GenAI.
    - Loads model once (provider: 'cuda' | 'cpu' | 'dml')
    - Accepts image path or RGB numpy array (HxWx3, uint8)
    - Returns strict JSON fields: decision, center{x,y}, confidence, reasons[], violations[], raw_text
    """

    def __init__(
            self,
            model_dir: str = "./gpu/gpu-int4-rtn-block-32",
            provider: str = "cuda",
    ) -> None:
        self.model_dir = model_dir
        self.provider = provider.lower()
        self.debug = True

        cfg = og.Config(self.model_dir)
        cfg.clear_providers()
        cfg.append_provider(provider)
        self.model = og.Model(cfg)
        self.processor = self.model.create_multimodal_processor()
        self.tokenizer = og.Tokenizer(self.model)
        self.stream = self.processor.create_stream()  # for streaming decode
        if self.debug:
            print("Model type:", self.model.type)

    # ---------- helpers ----------
    @staticmethod
    def _to_paths(images: Union[str, np.ndarray, List[str]]) -> (List[str], List[str]):
        """
        Accept a single path, RGB ndarray, or a list of paths.
        Return (image_paths, temp_files_created).
        """
        temps: List[str] = []
        if isinstance(images, list):
            # list of paths
            for p in images:
                if not os.path.exists(p):
                    raise FileNotFoundError(f"Image file not found: {p}")
            return images, temps

        if isinstance(images, str):
            if not os.path.exists(images):
                raise FileNotFoundError(f"Image file not found: {images}")
            return [images], temps

        if isinstance(images, np.ndarray):
            if images.ndim != 3 or images.shape[2] != 3:
                raise ValueError("NumPy image must be HxWx3 RGB.")
            arr = images if images.dtype == np.uint8 else np.clip(images, 0, 255).astype(np.uint8)
            tmp = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
            Image.fromarray(arr).save(tmp.name)
            tmp.close()
            temps.append(tmp.name)
            return [tmp.name], temps

        raise TypeError("images must be path, list of paths, or RGB numpy array.")

    @staticmethod
    def _fixed_prompt() -> str:
        rules_block = (
            "- Minimum obstacle-free radius ≥ 20 px\n"
            "- Distance from landing center to nearest obstacle ≥ 10 px\n"
            "- Estimated ground slope ≤ 8°\n"
            "- Forbidden: water, crowd, vehicles, trees, power lines, rocks, obstacles\n"
            "- Preferred: open flat ground, paved/level surfaces or grass or dirt\n"
            "- Not preferred: road, roof or strong glare\n"
            "- Lighting: if too dark or overexposed, prefer \"no_land\""
        )
        schema_block = (
            "{\n"
            "  \"decision\": \"land\" | \"no_land\",\n"
            "  \"center\": {\"x\": <int>, \"y\": <int>},\n"
            "  \"confidence\": <float in [0,1]>,\n"
            "  \"reasons\": [\"short bullets\"],\n"
            "  \"violations\": [\"which rules are violated (if any)\"],\n"
            "  \"description\": \"describe related objects and areas\"\n"
            "}"
        )
        return (
            "You are a UAV emergency-landing assistant.\n"
            "Use the input image and the following SAFETY RULES to choose a safe landing center.\n\n"
            "SAFETY RULES (fixed):\n"
            f"{rules_block}\n\n"
            "Coordinate system: pixel coordinates with origin at the top-left (x→right, y→down), the bounding box weight and height is 50.\n"
            "Be conservative: if rules cannot be satisfied or you are uncertain, respond with \"no_land\".\n\n"
            "OUTPUT: Return JSON ONLY (no extra text), strictly following this schema:\n"
            f"{schema_block}\n"
        )

    def infer(self,
              images: Union[str, np.ndarray, List[str]],
              max_length: int = 8192,
              temperature: float = 0.0,
              top_p: float = 0.9,
              top_k: int = 40) -> Dict[str, Any]:

        image_paths, temps = self._to_paths(images)
        num_imgs = len(image_paths)
        if num_imgs == 0:
            raise ValueError("No image provided.")

        # Build og.Images from paths (exactly like official)
        og_images = og.Images.open(*image_paths)

        # Build messages like the official example
        prompt_text = self._fixed_prompt()
        if self.model.type == "phi3v":
            # phi3v expects image tags in the user message, one per image
            content = "".join([f"<|image_{i + 1}|>\n" for i in range(num_imgs)]) + prompt_text
            messages = [{"role": "user", "content": content}]
        else:
            # Gemma3-style multimodal (structured content)
            content_list = [{"type": "image"} for _ in range(num_imgs)]
            content_list.append({"type": "text", "text": prompt_text})
            messages = [{"role": "user", "content": content_list}]

        # Apply chat template
        msg_json = json.dumps(messages)
        prompt = self.tokenizer.apply_chat_template(msg_json, add_generation_prompt=True)

        # (Safety) ensure tag count matches number of images for phi3v
        if self.model.type == "phi3v":
            seen = set(re.findall(r"<\|image_(\d+)\|>", prompt))
            if self.debug:
                print(f"[debug] tags={sorted(seen)}  images={num_imgs}")
            if len(seen) != num_imgs:
                raise RuntimeError(f"Image tag count ({len(seen)}) != number of images ({num_imgs}).")

        try:
            # Encode multimodal
            inputs = self.processor(prompt, images=og_images)

            # Generator params and streaming loop (exactly the official style)
            params = og.GeneratorParams(self.model)
            params.set_search_options(max_length=max_length, temperature=temperature, top_p=top_p, top_k=top_k)
            gen = og.Generator(self.model, params)
            gen.set_inputs(inputs)

            decoded = ""
            start = time.time()
            while not gen.is_done():
                gen.generate_next_token()
                new_token = gen.get_next_tokens()[0]
                decoded += self.stream.decode(new_token)
        finally:
            for f in temps:
                try:
                    os.unlink(f)
                except OSError:
                    pass
            try:
                del gen
            except Exception:
                pass

        # Extract JSON
        m = re.search(r"\{.*\}", decoded, flags=re.S)
        if not m:
            raise RuntimeError(f"Model did not return JSON. Raw output:\n{decoded}")
        try:
            data = json.loads(m.group(0))
        except Exception as e:
            raise RuntimeError(f"Failed to parse JSON: {e}\nRaw:\n{decoded}")

        # Normalize
        decision = str(data.get("decision", "no_land"))
        center = data.get("center", {}) or {}
        try:
            cx = int(center.get("x", 0));
            cy = int(center.get("y", 0))
        except Exception:
            cx, cy = 0, 0
        conf = float(data.get("confidence", 0.0))
        reasons = data.get("reasons", []) or []
        violations = data.get("violations", []) or []
        description = data.get("description", "None") or "None"

        return {
            "decision": decision,
            "center": {"x": cx, "y": cy},
            "confidence": conf,
            "reasons": reasons if isinstance(reasons, list) else [str(reasons)],
            "violations": violations if isinstance(violations, list) else [str(violations)],
            "description": description,
            "raw_text": decoded,
        }

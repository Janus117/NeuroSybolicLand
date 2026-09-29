#!/bin/bash

# Complete model conversion pipeline: PyTorch/ONNX -> TensorRT
# Usage: ./convert_model_to_tensorrt.sh --help

set -e  # Exit on any error

# Default values
INPUT_MODEL=""
OUTPUT_ENGINE=""
MODEL_TYPE=""
INPUT_SIZE="1 3 640 640"
PRECISION="fp16"
MAX_BATCH_SIZE=1
WORKSPACE_SIZE=$((1<<30))  # 1GB
VERBOSE=false
KEEP_INTERMEDIATE=false

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

function print_usage() {
    echo "Usage: $0 [OPTIONS]"
    echo ""
    echo "Convert PyTorch or ONNX models to TensorRT engine format"
    echo ""
    echo "Required options:"
    echo "  --input MODEL_PATH          Path to input model (.pt, .pth, or .onnx)"
    echo "  --output ENGINE_PATH        Path for output TensorRT engine (.engine)"
    echo ""
    echo "Optional options:"
    echo "  --input-size \"B C H W\"       Input tensor size (default: \"1 3 640 640\")"
    echo "  --precision PRECISION       Precision mode: fp32, fp16, int8 (default: fp16)"
    echo "  --max-batch-size SIZE       Maximum batch size (default: 1)"
    echo "  --workspace-size SIZE       Workspace size in bytes (default: 1GB)"
    echo "  --verbose                   Enable verbose output"
    echo "  --keep-intermediate         Keep intermediate ONNX file (for PyTorch input)"
    echo "  --help                      Show this help message"
    echo ""
    echo "Examples:"
    echo "  # Convert PyTorch model to TensorRT"
    echo "  $0 --input model.pt --output model.engine"
    echo ""
    echo "  # Convert ONNX model with custom settings"
    echo "  $0 --input model.onnx --output model.engine --precision fp32 --verbose"
    echo ""
    echo "  # Convert PyTorch model with custom input size"
    echo "  $0 --input model.pth --output model.engine --input-size \"1 3 416 416\""
}

function log_info() {
    echo -e "${GREEN}[INFO]${NC} $1"
}

function log_warn() {
    echo -e "${YELLOW}[WARN]${NC} $1"
}

function log_error() {
    echo -e "${RED}[ERROR]${NC} $1"
    exit 1
}

function check_dependencies() {
    log_info "Checking dependencies..."
    
    # Check Python packages
    python3 -c "import torch" 2>/dev/null || log_error "PyTorch not found. Install with: pip install torch"
    python3 -c "import onnx" 2>/dev/null || log_error "ONNX not found. Install with: pip install onnx"
    python3 -c "import tensorrt" 2>/dev/null || log_error "TensorRT Python not found. Install TensorRT and python3-libnvinfer-dev"
    
    log_info "All dependencies found!"
}

function detect_model_type() {
    local input_file="$1"
    
    if [[ "$input_file" == *.pt ]] || [[ "$input_file" == *.pth ]]; then
        echo "pytorch"
    elif [[ "$input_file" == *.onnx ]]; then
        echo "onnx"
    else
        log_error "Unsupported model format. Supported: .pt, .pth, .onnx"
    fi
}

function convert_pytorch_to_onnx() {
    local pytorch_model="$1"
    local onnx_model="$2"
    local input_size="$3"
    local verbose_flag="$4"
    
    log_info "Converting PyTorch model to ONNX..."
    
    local cmd="python3 $(dirname $0)/convert_pytorch_to_onnx.py --model \"$pytorch_model\" --output \"$onnx_model\" --input-size $input_size"
    
    if [[ "$verbose_flag" == "true" ]]; then
        eval $cmd
    else
        eval $cmd > /dev/null 2>&1
    fi
    
    if [[ $? -eq 0 ]]; then
        log_info "PyTorch to ONNX conversion successful!"
    else
        log_error "PyTorch to ONNX conversion failed!"
    fi
}

function convert_onnx_to_tensorrt() {
    local onnx_model="$1"
    local engine_model="$2"
    local precision="$3"
    local max_batch_size="$4"
    local workspace_size="$5"
    local verbose_flag="$6"
    
    log_info "Converting ONNX model to TensorRT engine..."
    
    local cmd="python3 $(dirname $0)/convert_onnx_to_tensorrt.py --onnx \"$onnx_model\" --engine \"$engine_model\" --precision $precision --max-batch-size $max_batch_size --workspace-size $workspace_size"
    
    if [[ "$verbose_flag" == "true" ]]; then
        cmd="$cmd --verbose"
    fi
    
    eval $cmd
    
    if [[ $? -eq 0 ]]; then
        log_info "ONNX to TensorRT conversion successful!"
    else
        log_error "ONNX to TensorRT conversion failed!"
    fi
}

# Parse command line arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --input)
            INPUT_MODEL="$2"
            shift 2
            ;;
        --output)
            OUTPUT_ENGINE="$2"
            shift 2
            ;;
        --input-size)
            INPUT_SIZE="$2"
            shift 2
            ;;
        --precision)
            PRECISION="$2"
            shift 2
            ;;
        --max-batch-size)
            MAX_BATCH_SIZE="$2"
            shift 2
            ;;
        --workspace-size)
            WORKSPACE_SIZE="$2"
            shift 2
            ;;
        --verbose)
            VERBOSE=true
            shift
            ;;
        --keep-intermediate)
            KEEP_INTERMEDIATE=true
            shift
            ;;
        --help)
            print_usage
            exit 0
            ;;
        *)
            log_error "Unknown option: $1"
            ;;
    esac
done

# Validate required arguments
if [[ -z "$INPUT_MODEL" ]]; then
    log_error "Input model path is required. Use --input MODEL_PATH"
fi

if [[ -z "$OUTPUT_ENGINE" ]]; then
    log_error "Output engine path is required. Use --output ENGINE_PATH"
fi

if [[ ! -f "$INPUT_MODEL" ]]; then
    log_error "Input model file not found: $INPUT_MODEL"
fi

# Create output directory if it doesn't exist
mkdir -p "$(dirname "$OUTPUT_ENGINE")"

# Detect model type
MODEL_TYPE=$(detect_model_type "$INPUT_MODEL")
log_info "Detected model type: $MODEL_TYPE"

# Check dependencies
check_dependencies

# Start conversion process
log_info "Starting model conversion pipeline..."
log_info "Input: $INPUT_MODEL"
log_info "Output: $OUTPUT_ENGINE"
log_info "Input size: $INPUT_SIZE"
log_info "Precision: $PRECISION"

if [[ "$MODEL_TYPE" == "pytorch" ]]; then
    # PyTorch -> ONNX -> TensorRT
    TEMP_ONNX="${OUTPUT_ENGINE%.engine}.onnx"
    
    convert_pytorch_to_onnx "$INPUT_MODEL" "$TEMP_ONNX" "$INPUT_SIZE" "$VERBOSE"
    convert_onnx_to_tensorrt "$TEMP_ONNX" "$OUTPUT_ENGINE" "$PRECISION" "$MAX_BATCH_SIZE" "$WORKSPACE_SIZE" "$VERBOSE"
    
    if [[ "$KEEP_INTERMEDIATE" == "false" ]]; then
        rm -f "$TEMP_ONNX"
        log_info "Removed intermediate ONNX file"
    else
        log_info "Intermediate ONNX file saved: $TEMP_ONNX"
    fi
    
elif [[ "$MODEL_TYPE" == "onnx" ]]; then
    # ONNX -> TensorRT
    convert_onnx_to_tensorrt "$INPUT_MODEL" "$OUTPUT_ENGINE" "$PRECISION" "$MAX_BATCH_SIZE" "$WORKSPACE_SIZE" "$VERBOSE"
fi

# Verify output file exists
if [[ -f "$OUTPUT_ENGINE" ]]; then
    ENGINE_SIZE=$(du -h "$OUTPUT_ENGINE" | cut -f1)
    log_info "Conversion completed successfully!"
    log_info "TensorRT engine saved: $OUTPUT_ENGINE ($ENGINE_SIZE)"
    echo ""
    log_info "To use in your ROS2 node:"
    echo "ros2 run autoland_marker_detection marker_detector_node --ros-args -p engine_file_path:=$OUTPUT_ENGINE"
else
    log_error "Conversion failed - output file not created"
fi 
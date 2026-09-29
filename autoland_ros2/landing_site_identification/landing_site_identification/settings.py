
DATA_DIR = '/home/yao/Documents/drone_semantic_segmentation/dataset/semantic_drone_dataset/original_images'
DATA_TRAIN = ['141', '479', '475', '510', '530', '111', '543', '281', '540', '326', '235', '126',
 '304', '001', '219', '373', '322', '045', '053', '277', '508', '055', '467', '078',
 '498', '347', '476', '303', '500', '166', '290', '159', '376', '161', '335', '509',
 '561', '233', '113', '101', '421', '390', '594', '225', '288', '493', '406', '416',
 '236', '138', '583', '137', '316', '289', '502', '068', '452', '005', '246', '165',
 '232', '011', '062', '139', '380', '564', '435', '465', '536', '431', '461', '292',
 '596', '110', '346', '135', '598', '301', '524', '043', '206', '095', '104', '512',
 '077', '378', '554', '366', '257', '147', '533', '208', '022', '579', '412', '200',
 '480', '164', '382', '321', '016', '116', '356', '216', '000', '592', '259', '398',
 '065', '334', '149', '172', '221', '163', '194', '021', '060', '248', '386', '175',
 '195', '473', '311', '213', '214', '102', '464', '058', '330', '410', '458', '348',
 '080', '556', '484', '074', '355', '576', '261', '263', '192', '052', '215', '306',
 '531', '188', '538', '026', '006', '310', '563', '229', '447', '092', '265', '320',
 '018', '385', '420', '323', '153', '239', '338', '255', '015', '121', '470', '086',
 '273', '455', '123', '426', '585', '442', '176', '059', '318', '004', '174', '437',
 '361', '295', '044', '409', '549', '419', '532', '262', '019', '099', '100', '156',
 '451', '345', '148', '182', '120', '162', '381', '462', '171', '299', '003', '230',
 '223', '179', '375', '181', '140', '075', '204', '008', '457', '525', '443', '501',
 '118', '526', '507', '411', '133', '002', '513', '220', '593', '388', '367', '079',
 '560', '559', '178', '413', '314', '049', '063', '488', '155', '186', '244', '521',
 '117', '160', '167', '146', '430', '403', '199', '329', '429', '545', '414', '250',
 '287', '170', '566', '515', '112', '341', '569', '089', '119', '272', '391', '081',
 '122', '271', '209', '588', '041', '582', '313', '344', '587', '023', '088', '177',
 '031', '427', '202', '349', '040', '302', '518', '309', '573', '372', '106', '339',
 '296', '275', '423', '051', '098', '071', '198', '517', '558', '057', '565', '485',
 '154', '491', '570', '103', '494', '324']

DATA_VAL = ['567', '150', '228', '305', '276', '568', '535', '294', '440', '158', '134', '325',
 '028', '424', '445', '038', '243', '109', '574', '240', '590', '478', '185', '584',
 '157', '260', '226', '544', '251', '454', '446', '489', '234', '342', '428', '207',
 '222', '312', '190', '580', '180', '173', '238', '128', '537', '433', '136', '014',
 '529', '363', '252', '463', '434', '397']

DATA_TEST = ['237', '332', '035', '013', '351', '389', '042', '283', '083', '266', '514', '438',
 '425', '408', '439', '393', '217', '499', '107', '591', '258', '472', '056', '145',
 '444', '460', '586', '551', '497', '124', '130', '070', '331', '572', '383', '474',
 '298', '047', '073', '193']

def set_rules(context):
        print(f"Setting rules for context: {context}")
        if context == 'delivery':
                rules_str = ["∀x, y: landable_area(x) ∧ water(y) ∧ near_to(x, y) → is_dangerous(x)",
                "∀x, y: landable_area(x) ∧ tree(y) ∧ near_to(x, y) → is_dangerous(x)",
                # "∀x: landable_area(x) ∧ is_wet(x) → is_dangerous(x)",
                # "∀x: landable_area(x) ∧ ¬is_flat(x) → is_dangerous(x)",
                # "∀x: landable_area(x) ∧ ¬is_smooth(x) → is_dangerous(x)",
                # "∀x: landable_area(x) ∧ ¬is_stable(x) → is_dangerous(x)",
                "∀x, y: landable_area(x) ∧ rocks(y) ∧ contain(x, y) ∧ is_large_area(y) → is_dangerous(x)",
                "∀x, y: landable_area(x) ∧ vegetation(y) ∧ contain(x, y) ∧ is_large_area(y) → is_dangerous(x)",
                #     "∀x, y: landable_area(x) ∧ roof(y) ∧ adjacent_to(x, y) → is_unaccessible(x)",
                "∀x, y: paved-area(x) ∧ car(y) ∧ contain(x, y) → is_dangerous(x)",
                "∀x, y: paved-area(x) ∧ obstacle(y) ∧ contain(x, y) ∧ is_large_area(y) → is_dangerous(x)",
                # "∀x: grass(x) ∧ is_wet(x) → is_unstable(x)",
                "∀x, y: paved-area(x) ∧ person(y) ∧ contain(x, y) → is_dangerous(x)",
                "∀x, y: paved-area(x) ∧ dog(y) ∧ contain(x, y) → is_dangerous(x)",
                #     "∀x, y: landable_area(x) ∧ fence(y) ∧ adjacent_to(x, y) →  is_unaccessible(x)",
                "∀x, y: landable_area(x) ∧ pool(y) ∧ adjacent_to(x, y) → is_dangerous(x))",
                ]

                rule_natural = {
                "∀x, y: landable_area(x) ∧ tree(y) ∧ near_to(x, y) → is_dangerous(x)":"dangerous because the landable area is near the tree",
                "∀x, y: landable_area(x) ∧ water(y) ∧ near_to(x, y) → is_dangerous(x)": "dangerous because the landable area is near the water",
                "∀x, y: landable_area(x) ∧ rocks(y) ∧ contain(x, y) ∧ is_large_area(y) → is_dangerous(x)": "dangerous because the landable area contains large rocks",
                "∀x, y: landable_area(x) ∧ vegetation(y) ∧ contain(x, y) ∧ is_large_area(y) → is_dangerous(x)": "dangerous because the landable area contains large vegetation",
                "∀x, y: paved-area(x) ∧ person(y) ∧ contain(x, y) → is_dangerous(x)": "dangerous because the paved area contains a person",
                "∀x, y: paved-area(x) ∧ dog(y) ∧ contain(x, y) → is_dangerous(x)": "dangerous because the paved area contains a dog",
                "∀x, y: landable_area(x) ∧ pool(y) ∧ adjacent_to(x, y) → is_dangerous(x)": "dangerous because the landable area is near the pool",
                "∀x, y: paved-area(x) ∧ car(y) ∧ contain(x, y) → is_dangerous(x)": "dangerous because the landable area contains a car",
                "∀x, y: paved-area(x) ∧ obstacle(y) ∧ contain(x, y) ∧ is_large_area(y) → is_dangerous(x)": "dangerous because the landable area contains large obstacles",
                }
        elif context == 'emergency':
                rules_str = []
                rule_natural = {}
        elif context == 'rescue':
                rules_str = ["∀x, y: paved-area(x) ∧ person(y) ∧ contain(x, y) → has_target(x)", "∀x, y: landable_area(x) ∧ person(y) ∧ contain(x, y) → has_target(x)"]
                rule_natural = {"∀x, y: paved-area(x) ∧ person(y) ∧ contain(x, y) → has_target(x)": "has rescue target because the paved area contains a person", "∀x, y: landable_area(x) ∧ person(y) ∧ contain(x, y) → has_target(x)": "has rescue target because the landable area contains a person"}

        return rules_str, rule_natural


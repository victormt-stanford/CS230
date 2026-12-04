# Schematic symbol detection dataset - Section E drawings

Source: 84 EPLAN drawings ("templates/section E only"), 226 schematic pages,
rendered at 200 DPI. 4,932 boxes, 51 classes (30 device symbols + 21 cable colours).

## Folders
- images/train, images/val       page images (PNG)
- labels/train, labels/val       YOLO labels: class cx cy w h (normalised 0-1)
- data.yaml                      YOLO (Ultralytics) config
- annotations_train_coco.json    COCO for torchvision fasterrcnn_resnet50_fpn_v2
- annotations_val_coco.json      (category ids start at 1; 0 = background)
- preview/                       every page with its boxes drawn, for review
- stats.json                     box counts per class and split
- verify_dataset.py              independent format check (python verify_dataset.py .)
- tools/                         scripts that generated the dataset, plus the
                                 Label Studio converters
- label_studio/                  Label Studio project config + import file
                                 (see label_studio/LABEL_STUDIO_README.md)

## Labelling rules
- Boxes cover the drawn symbol only. Device tags, ratings and pin numbers are left
  outside the box (they will be read separately by the text model).
- The class comes from the symbol as drawn, not from the tag. A circuit breaker drawn
  with the wrong symbol is labelled by what is drawn.
  Exception: power_supply, drive, safety_relay, hmi, control_module are drawn as plain
  rectangles in EPLAN, so the rectangle is located from the geometry and its type is
  taken from the tag suffix (PWS, VFD/MM/SM/VSM, SRM, HMI, NS). These annotations carry
  "class_source" in the COCO attributes.
- Disconnects are labelled circuit_breaker (as in instructions slide 1).
- Motors: one class, no forward/reverse/speed split.
- Cables: only the colour code is boxed (e.g. "BK"), class cable_<CODE> from the
  IEC 757 table. The wire size and wire number are not labelled.
- Not labelled: wires, junction dots, wire-number ticks, cross references (E139, F100),
  revision bubbles, title block, notes, tables.

## Split
Validation = whole drawing families never seen in training:
EC-OPER*, EC-PUSH*, ECS-444*, ECS-512*, ECS-519*  (42 pages). Near-identical
drawing variants (e.g. ECS-5191..5196) are kept together so validation is honest.

## Known limits
- Rare classes (fewer than 20 boxes): fuse, contact_changeover, safety_relay,
  motor_protector, fan, emergency_stop, selector_switch, limit_switch, switch,
  solenoid, surge_suppressor, hmi, control_module, and most cable colours other than
  BK/GNYE/WHOG/OG/BU/RD. Some have no validation examples.
- No examples at all: plc_module, cable_VT, cable_GD, cable_TQ, cable_SR, cable_WHGN.
  They stay in the class list so IDs remain stable as more drawings are added.
- ECS-5105 contained hand-drawn red/blue/pink markup (the instruction examples); it was
  removed before rendering so the model never sees answer boxes in the image.
- Boxes were produced automatically from the drawing geometry and checked by sampling
  pages. Review the preview/ folder and report any page that looks wrong.

# Reviewing the dataset in Label Studio

This folder contains:
- `label_config.xml` - the labelling interface with all 51 classes
- `tasks.json` - all 226 pages with their 4,932 boxes, loaded as annotations

The scripts are in `../tools/`:
- `make_label_studio.py` - regenerates these files from the dataset
- `label_studio_to_dataset.py` - turns your corrected export back into YOLO + COCO

Label Studio reads the images straight from your disk, so nothing is uploaded.

## 1. Install (once)

Use a separate environment, because Label Studio pins many packages:

    python3 -m venv ~/ls-env
    source ~/ls-env/bin/activate
    python3 -m pip install label-studio

## 2. Start Label Studio with local file access

`DOCUMENT_ROOT` must be the folder that CONTAINS `PHMI_full_dataset`
(here, the folder where you unzipped it). Keep the quotes, because the path has spaces.

    source ~/ls-env/bin/activate
    export LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED=true
    export LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT="/Users/victormtzc/Documents/EPLAN/Update 2026/templates/section E only"
    label-studio start

Your browser opens at http://localhost:8080. Create an account (it stays local).

## 3. Create the project

1. **Create Project** and give it a name.
2. **Labeling Setup**, then **Custom template**. Delete the example, paste the whole
   contents of `label_config.xml`, and **Save**.
3. **Settings**, then **Cloud Storage**, then **Add Source Storage**:
   - Storage type: **Local files**
   - Absolute local path:
     `/Users/victormtzc/Documents/EPLAN/Update 2026/templates/section E only/PHMI_full_dataset/images`
   - **Add Storage**. Do NOT press "Sync": syncing would add every image a second
     time without its boxes. The storage only gives Label Studio permission to read
     the folder.
4. Back on the project page: **Import**, then choose `tasks.json`, then **Import**.

You should see 226 tasks, each already marked as annotated.

## 4. Review and correct

- Open a task. Boxes are shown with their class, and each box's device tag (when known)
  appears in the region's details.
- Fix a class: select the box, then click the correct label (or use its shortcut key).
- Fix a box: drag its corners. Delete a wrong box with Backspace.
- Add a missed symbol: pick the label, then drag a box around the symbol only
  (not the tag text).
- Click **Update** to save each page.
- Useful filters on the task list: `source_pdf` (one drawing at a time) and `split`.

Rules to keep consistent: box the drawn symbol only, classify by what is drawn (not by
the tag), and for cables box only the colour code (for example "BK").

## 5. Export and rebuild the dataset

1. Project page: **Export**, then **JSON** (not JSON-MIN, not YOLO). Save the file,
   for example `export.json`.
2. Convert it, keeping the original class numbers:

       python3 PHMI_full_dataset/tools/label_studio_to_dataset.py export.json PHMI_full_dataset PHMI_reviewed

3. Check it:

       python3 PHMI_full_dataset/verify_dataset.py PHMI_reviewed

Use this converter instead of Label Studio's built-in YOLO export: the built-in export
can number the classes in a different order, which would silently scramble the class IDs
used by training.

**Adding a new class:** add it at the END of the `<RectangleLabels>` list in
`label_config.xml` (Settings, then Labeling Interface) AND at the end of `classes.txt`
and `data.yaml`, so that the existing class numbers don't change.

## Troubleshooting

- **Images don't load (broken image or 403):** check that `DOCUMENT_ROOT` is the folder
  that contains `PHMI_full_dataset`, that the Local files storage from step 3.3 exists,
  and that you started Label Studio from the same terminal where you ran the two
  `export` lines.
- **Images were moved:** set `DOCUMENT_ROOT` to the new parent folder. No need to
  regenerate `tasks.json`, because its paths are relative to that folder.

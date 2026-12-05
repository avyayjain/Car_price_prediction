# Data Dictionary — CarDekho Used-Car Price Intelligence

> **Status (Phase 00):** Pending Phase 01 dataset acquisition and Phase 02 CSV inspection.
> Per project rules, no dataset columns, data types, distributions, or statistics are invented prior to inspecting the actual raw CSV file in `data/raw/`.

---

## Dataset Provenance *(To be completed in Phase 01)*

- **Source / Origin:** *Pending Phase 01 acquisition*
- **Raw File Path:** *Pending (`configs/config.yaml` -> `data.raw_filename: null`)*
- **Row Count:** *Pending CSV inspection*
- **Column Count:** *Pending CSV inspection*
- **Target Variable:** `selling_price` (INR, continuous)

---

## Column Definitions Template *(To be populated after inspecting CSV in Phase 01/02)*

| Column Name | Raw Dtype | Parsed Dtype | Description | Unit / Values | Missing Count (%) | Validation Rules |
|---|---|---|---|---|---|---|
| `selling_price` | *TBD* | *TBD* | Target variable: vehicle selling price | INR | *TBD* | Continuous, numeric, finite, > 0 |
| *Additional columns* | *TBD* | *TBD* | *To be documented from actual CSV* | *TBD* | *TBD* | *TBD* |

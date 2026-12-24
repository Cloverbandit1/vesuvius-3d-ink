# Training and Held-Out Validation Regions (8-9 um Native 3D Ink Dataset)

- Total manifest cubes: 5646 (5039 train, 607 val raw -> **528 val deduplicated** against train CT cube coordinates).
- Reserved-region audit from manifest: `{"rows": 5646, "violations": 0, "gp_scrolls_checked": ["PHerc0125", "PHerc0191", "PHerc0211", "PHerc0257", "PHerc0268", "PHerc0358", "PHerc0800", "PHerc0813", "PHerc0826", "PHerc1203", "PHerc1218", "PHerc1447", "PHerc1545"]}` (0 violations).
- Cube size: 128 x 128 x 128 voxels (z, y, x).

| Split | Scroll | Voxel (um) | Segment ID | Cubes | Z range | Y range | X range | Ink voxels | Sup voxels |
|---|---|---:|---|---:|---|---|---|---:|---:|
| train | PHerc0009B | 8.64 | `20250919125754-auto_grown_20250919055754487_inp_hr` | 281 | 6528..8192 | 3840..4608 | 3200..5888 | 24447 | 109076 |
| train | PHerc0139 | 9.362 | `20250108000005-w030_2025010818` | 95 | 3840..5632 | 2688..4096 | 3328..4224 | 9229 | 29866 |
| train | PHerc0139 | 9.362 | `20250831000000-w040_2025083102` | 205 | 3072..8064 | 2432..4608 | 1664..4480 | 26710 | 60595 |
| train | PHerc0139 | 9.362 | `20260108000000-w041_2026010816` | 63 | 4224..7808 | 2432..4736 | 2816..4480 | 8594 | 20671 |
| train | PHerc0139 | 9.362 | `20260112000000-w043_2026011217` | 56 | 6016..7680 | 3072..4224 | 1664..4608 | 7539 | 17051 |
| train | PHerc0139 | 9.362 | `20260115000000-w044_2026011522` | 202 | 5504..7168 | 2944..4736 | 2688..4608 | 20063 | 77975 |
| train | PHerc0139 | 9.362 | `20260126000000-w045_2026012619` | 79 | 3072..7168 | 3456..4224 | 2048..4736 | 5580 | 21505 |
| train | PHerc0139 | 9.362 | `20260302000000-w039_2026030210` | 75 | 3840..4992 | 3200..4352 | 2176..4480 | 6755 | 21382 |
| train | PHerc0500P2 | 9.362 | `20250825181859--1` | 241 | 2944..6272 | 1536..2176 | 256..2816 | 23777 | 111658 |
| train | PHerc0814 | 9.362 | `20260226000000-46527_2um_try2` | 67 | 3456..4352 | 2944..3968 | 1536..2432 | 7298 | 23074 |
| train | PHerc1667 | 7.91 | `20240304141531-w013_20240304141531_flatboi` | 473 | 3456..10496 | 384..2688 | 768..2688 | 39462 | 131409 |
| train | PHerc1667 | 7.91 | `20240304144031-w018_20240304144031_flatboi` | 1965 | 2560..10496 | 512..2944 | 512..2944 | 139290 | 621482 |
| train | PHerc1667 | 7.91 | `20240304161941-w023_20240304161941_flatboi` | 792 | 2688..9344 | 384..3072 | 384..3072 | 55328 | 235169 |
| train | PHerc1667 | 7.91 | `20251208130119-w028_20251208130119156_flatboi` | 183 | 2816..7808 | 1280..3072 | 384..2944 | 12929 | 48985 |
| train | PHerc1667 | 7.91 | `20251212185248-w029_20251212185248662_flatboi` | 262 | 2688..8704 | 640..3072 | 256..2688 | 17192 | 62400 |
| val_dedup | PHerc0139 | 9.362 | `20260317000000-w035_2026031718` | 112 | 3456..5504 | 2304..4096 | 3072..4352 | 10758 | 34400 |
| val_dedup | PHerc1667 | 7.91 | `20251223230000-w031_2025122323_flatboi` | 416 | 2688..8704 | 256..3072 | 256..3200 | 27878 | 112217 |

## Source Volume URLs
- **PHerc0009B**: `https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0009B/volumes/20250521125136-8.640um-1.2m-116keV-masked.zarr`
- **PHerc0139**: `https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr`
- **PHerc0500P2**: `https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0500P2/volumes/20250820143440-9.362um-1.2m-113keV-masked.zarr`
- **PHerc0814**: `https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0814/volumes/20250804134230-9.362um-1.2m-113keV-masked.zarr`
- **PHerc1667**: `https://dl.ash2txt.org/full-scrolls/Scroll4/PHerc1667.volpkg/volumes_zarr/20231117161658.zarr`

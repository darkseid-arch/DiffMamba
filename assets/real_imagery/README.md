# Real aerial imagery examples

Two real image/reference pairs are extracted from Figure 8 of:

Zhen Wang, Nan Xu, Zhuhong You and Shanwen Zhang (2025). *DiffMamba: semantic diffusion guided feature modeling network for semantic segmentation of remote sensing images*. GIScience & Remote Sensing 62(1), 2484829. [DOI](https://doi.org/10.1080/15481603.2025.2484829).

The supplied publication states [Creative Commons Attribution-NonCommercial 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Retain attribution and the non-commercial condition; this is separate from the MIT code license and original ISPRS dataset terms.

The input images retain the false-color bands shown in the article. The `_reference.png` files are compressed printed panels, not raw evaluation masks. No published prediction panel is repackaged as a newly computed model result. No AI generation or model inference was used. The HTML embeds these same four PNG files and requires no network to display them.

Coordinates below refer to the decoded 2000x1541 embedded Figure 8 image; PNG hashes identify the cropped assets. No resizing or label-color reinterpretation was applied.

```json
{
  "article": "Wang, Zhen; Xu, Nan; You, Zhuhong; Zhang, Shanwen (2025). DiffMamba: semantic diffusion guided feature modeling network for semantic segmentation of remote sensing images. GIScience & Remote Sensing 62(1), 2484829.",
  "doi": "10.1080/15481603.2025.2484829",
  "license": "CC BY-NC 4.0",
  "source": "Supplied publication PDF, Figure 8, PDF page 14, embedded X1.jpg (2000x1541 CMYK)",
  "source_decoded_rgb_sha256": "0a7771d6da04cb202b5aacdcd90010e66c3d7a2f72e03a5a014736ddf49bd45f",
  "modifications": "Decoded embedded publication figure, converted CMYK to RGB, cropped the original-image and ground-truth-labeled panels, saved PNG without resizing. No model inference or AI imagery.",
  "limits": "Reduced-resolution compressed publication panels, not original benchmark imagery/labels. False color retained. Qualitative display only, no dataset evaluation or training.",
  "samples": [
    {
      "id": "vaihingen-1",
      "dataset": "ISPRS Vaihingen (false color as published)",
      "figure": 8,
      "pdf_page": 14,
      "sample": 1,
      "metrics_allowed": false,
      "source_image_box": [
        6,
        3,
        281,
        277
      ],
      "source_reference_box": [
        291,
        3,
        566,
        277
      ],
      "width": 275,
      "height": 274,
      "image": "assets/real_imagery/vaihingen_01.png",
      "image_sha256": "e2cb01089061d1975e5f03da245912e3d105a29fd8edf339812e9c761a881518",
      "reference": "assets/real_imagery/vaihingen_01_reference.png",
      "reference_sha256": "0a7e15c9edb7e3f04565a4c9419dce58a5d2c55830e2f49ad2dff03a84b1eafd"
    },
    {
      "id": "vaihingen-2",
      "dataset": "ISPRS Vaihingen (false color as published)",
      "figure": 8,
      "pdf_page": 14,
      "sample": 2,
      "metrics_allowed": false,
      "source_image_box": [
        6,
        625,
        281,
        1018
      ],
      "source_reference_box": [
        291,
        625,
        566,
        1018
      ],
      "width": 275,
      "height": 393,
      "image": "assets/real_imagery/vaihingen_02.png",
      "image_sha256": "c217a41c8f9f24d17a2c4e1f7c1f4136d90d23cbd11bc8553c78a99b9a958076",
      "reference": "assets/real_imagery/vaihingen_02_reference.png",
      "reference_sha256": "e5ee9981cd9aac5580c17b18bfc40a71edcaabe6e4d414894623728b52047089"
    }
  ]
}
```

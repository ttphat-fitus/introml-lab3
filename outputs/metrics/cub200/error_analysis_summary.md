# CUB-200-2011 Error Analysis Summary (R23)

> Historical exploratory seed-42 record. Complete paired prediction sidecars are unavailable. The submission uses verified seed-0 image evidence in `docs/reports/`; the biological/visual explanations retained below are untested exploratory interpretations. This record is not a verified main-grid analysis.

> **Hyperparameter Note:** Evaluated across all 5,794 test images (200 species) at `k = 16`, `seed = 42` using R20's validation-selected hyperparameters: `C = 100.0` (L-BFGS Linear Probe) and `logit_mix` (`interior_mixture` with `alpha = 0.25`, `beta = 10.0`).

- **Classes improved ($\Delta > 0$):** 118 / 200 (59.0%)
- **Classes unchanged ($\Delta = 0$):** 47 / 200 (23.5%)
- **Classes degraded ($\Delta < 0$):** 35 / 200 (17.5%)

## Top-8 Most Improved Species
| Species | Test N | Baseline Acc | Improved (Mix) Acc | Gain |
| :--- | :---: | :---: | :---: | :---: |
| Northern Fulmar | 30 | 46.7% | 76.7% | +30.0 pp |
| American Three toed Woodpecker | 20 | 75.0% | 95.0% | +20.0 pp |
| Acadian Flycatcher | 29 | 34.5% | 51.7% | +17.2 pp |
| Black Tern | 30 | 60.0% | 76.7% | +16.7 pp |
| Pigeon Guillemot | 28 | 67.9% | 82.1% | +14.3 pp |
| Gray Kingbird | 29 | 75.9% | 89.7% | +13.8 pp |
| Gray Catbird | 29 | 65.5% | 79.3% | +13.8 pp |
| Brewer Sparrow | 29 | 44.8% | 58.6% | +13.8 pp |

## Top-8 Most Degraded Species
| Species | Test N | Baseline Acc | Improved (Mix) Acc | Delta |
| :--- | :---: | :---: | :---: | :---: |
| Red cockaded Woodpecker | 29 | 89.7% | 58.6% | -31.0 pp |
| Whip poor Will | 19 | 68.4% | 42.1% | -26.3 pp |
| Geococcyx | 30 | 90.0% | 73.3% | -16.7 pp |
| Bewick Wren | 30 | 63.3% | 46.7% | -16.7 pp |
| Sayornis | 30 | 66.7% | 50.0% | -16.7 pp |
| Bank Swallow | 30 | 60.0% | 46.7% | -13.3 pp |
| Clay colored Sparrow | 29 | 44.8% | 34.5% | -10.3 pp |
| Lincoln Sparrow | 29 | 62.1% | 51.7% | -10.3 pp |

## 16 Selected Representative Error Cases (`cub200_error_analysis_grid.png`)
| Error Category | Image ID | Ground Truth | Baseline | Mix |
| :--- | :--- | :--- | :--- | :--- |
| 1. Fine-Grained Intra-Genus Confusion | `061.Heermann_Gull/Heermann_Gull_0034_45693` | Heermann Gull | Heermann Gull | California Gull |
| 1. Fine-Grained Intra-Genus Confusion | `192.Downy_Woodpecker/Downy_Woodpecker_0098_184567` | Downy Woodpecker | American Three toed Woodpecker | American Three toed Woodpecker |
| 1. Fine-Grained Intra-Genus Confusion | `064.Ring_billed_Gull/Ring_Billed_Gull_0013_50180` | Ring billed Gull | California Gull | California Gull |
| 1. Fine-Grained Intra-Genus Confusion | `185.Bohemian_Waxwing/Bohemian_Waxwing_0101_796653` | Bohemian Waxwing | Cedar Waxwing | Cedar Waxwing |
| 2. Background / Habitat Spurious Shift | `011.Rusty_Blackbird/Rusty_Blackbird_0081_6967` | Rusty Blackbird | Rusty Blackbird | Shiny Cowbird |
| 2. Background / Habitat Spurious Shift | `135.Bank_Swallow/Bank_Swallow_0034_129496` | Bank Swallow | Sayornis | Least Flycatcher |
| 2. Background / Habitat Spurious Shift | `051.Horned_Grebe/Horned_Grebe_0014_34968` | Horned Grebe | Pomarine Jaeger | Hooded Merganser |
| 2. Background / Habitat Spurious Shift | `114.Black_throated_Sparrow/Black_Throated_Sparrow_0051_107217` | Black throated Sparrow | Black throated Sparrow | Rock Wren |
| 3. Occlusion, Pose & Plumage Shift | `107.Common_Raven/Common_Raven_0077_101349` | Common Raven | Fish Crow | Fish Crow |
| 3. Occlusion, Pose & Plumage Shift | `030.Fish_Crow/Fish_Crow_0071_25155` | Fish Crow | Common Raven | Common Raven |
| 3. Occlusion, Pose & Plumage Shift | `077.Tropical_Kingbird/Tropical_Kingbird_0027_69735` | Tropical Kingbird | Canada Warbler | Canada Warbler |
| 3. Occlusion, Pose & Plumage Shift | `128.Seaside_Sparrow/Seaside_Sparrow_0037_796531` | Seaside Sparrow | Rhinoceros Auklet | Rhinoceros Auklet |
| 4. Baseline Error Recovered by Mix | `054.Blue_Grosbeak/Blue_Grosbeak_0027_36703` | Blue Grosbeak | Orchard Oriole | Blue Grosbeak |
| 4. Baseline Error Recovered by Mix | `064.Ring_billed_Gull/Ring_Billed_Gull_0104_52614` | Ring billed Gull | White Pelican | Ring billed Gull |
| 4. Baseline Error Recovered by Mix | `133.White_throated_Sparrow/White_Throated_Sparrow_0038_128853` | White throated Sparrow | White crowned Sparrow | White throated Sparrow |
| 4. Baseline Error Recovered by Mix | `047.American_Goldfinch/American_Goldfinch_0131_32911` | American Goldfinch | Magnolia Warbler | American Goldfinch |

## Full 200-Species Comparison
<details>
<summary>Click to expand all 200 bird species (sorted by accuracy gain)</summary>

| Rank | Species | Test N | Baseline Acc | Improved (Mix) Acc | Delta |
| :---: | :--- | :---: | :---: | :---: | :---: |
| 1 | Northern Fulmar | 30 | 46.7% | 76.7% | +30.0 pp |
| 2 | American Three toed Woodpecker | 20 | 75.0% | 95.0% | +20.0 pp |
| 3 | Acadian Flycatcher | 29 | 34.5% | 51.7% | +17.2 pp |
| 4 | Black Tern | 30 | 60.0% | 76.7% | +16.7 pp |
| 5 | Pigeon Guillemot | 28 | 67.9% | 82.1% | +14.3 pp |
| 6 | Gray Kingbird | 29 | 75.9% | 89.7% | +13.8 pp |
| 7 | Gray Catbird | 29 | 65.5% | 79.3% | +13.8 pp |
| 8 | Brewer Sparrow | 29 | 44.8% | 58.6% | +13.8 pp |
| 9 | Winter Wren | 30 | 70.0% | 83.3% | +13.3 pp |
| 10 | Marsh Wren | 30 | 63.3% | 76.7% | +13.3 pp |
| 11 | Vesper Sparrow | 30 | 26.7% | 40.0% | +13.3 pp |
| 12 | Herring Gull | 30 | 23.3% | 36.7% | +13.3 pp |
| 13 | American Pipit | 30 | 50.0% | 63.3% | +13.3 pp |
| 14 | Caspian Tern | 30 | 53.3% | 66.7% | +13.3 pp |
| 15 | Tennessee Warbler | 29 | 31.0% | 41.4% | +10.3 pp |
| 16 | Golden winged Warbler | 29 | 69.0% | 79.3% | +10.3 pp |
| 17 | Laysan Albatross | 30 | 66.7% | 76.7% | +10.0 pp |
| 18 | Ringed Kingfisher | 30 | 66.7% | 76.7% | +10.0 pp |
| 19 | Indigo Bunting | 30 | 73.3% | 83.3% | +10.0 pp |
| 20 | White throated Sparrow | 30 | 60.0% | 70.0% | +10.0 pp |
| 21 | Mockingbird | 30 | 36.7% | 46.7% | +10.0 pp |
| 22 | Common Tern | 30 | 20.0% | 30.0% | +10.0 pp |
| 23 | Sage Thrasher | 30 | 70.0% | 80.0% | +10.0 pp |
| 24 | Pine Warbler | 30 | 46.7% | 56.7% | +10.0 pp |
| 25 | House Sparrow | 30 | 50.0% | 60.0% | +10.0 pp |
| 26 | Chipping Sparrow | 30 | 40.0% | 50.0% | +10.0 pp |
| 27 | Tropical Kingbird | 30 | 76.7% | 86.7% | +10.0 pp |
| 28 | Ovenbird | 30 | 70.0% | 80.0% | +10.0 pp |
| 29 | American Crow | 30 | 30.0% | 40.0% | +10.0 pp |
| 30 | Ivory Gull | 30 | 80.0% | 90.0% | +10.0 pp |
| 31 | Dark eyed Junco | 30 | 80.0% | 90.0% | +10.0 pp |
| 32 | Horned Grebe | 30 | 76.7% | 86.7% | +10.0 pp |
| 33 | Gadwall | 30 | 80.0% | 90.0% | +10.0 pp |
| 34 | Evening Grosbeak | 30 | 70.0% | 80.0% | +10.0 pp |
| 35 | California Gull | 30 | 36.7% | 46.7% | +10.0 pp |
| 36 | Eastern Towhee | 30 | 70.0% | 80.0% | +10.0 pp |
| 37 | Palm Warbler | 30 | 53.3% | 63.3% | +10.0 pp |
| 38 | Black billed Cuckoo | 30 | 53.3% | 63.3% | +10.0 pp |
| 39 | Mangrove Cuckoo | 23 | 73.9% | 82.6% | +8.7 pp |
| 40 | Yellow breasted Chat | 29 | 62.1% | 69.0% | +6.9 pp |
| 41 | Western Grebe | 30 | 90.0% | 96.7% | +6.7 pp |
| 42 | American Goldfinch | 30 | 90.0% | 96.7% | +6.7 pp |
| 43 | Pine Grosbeak | 30 | 73.3% | 80.0% | +6.7 pp |
| 44 | European Goldfinch | 30 | 93.3% | 100.0% | +6.7 pp |
| 45 | Horned Puffin | 30 | 93.3% | 100.0% | +6.7 pp |
| 46 | Myrtle Warbler | 30 | 73.3% | 80.0% | +6.7 pp |
| 47 | Louisiana Waterthrush | 30 | 76.7% | 83.3% | +6.7 pp |
| 48 | Barn Swallow | 30 | 73.3% | 80.0% | +6.7 pp |
| 49 | Yellow Warbler | 30 | 76.7% | 83.3% | +6.7 pp |
| 50 | Bobolink | 30 | 76.7% | 83.3% | +6.7 pp |
| 51 | Black footed Albatross | 30 | 63.3% | 70.0% | +6.7 pp |
| 52 | Canada Warbler | 30 | 56.7% | 63.3% | +6.7 pp |
| 53 | Henslow Sparrow | 30 | 56.7% | 63.3% | +6.7 pp |
| 54 | Fish Crow | 30 | 30.0% | 36.7% | +6.7 pp |
| 55 | Hooded Warbler | 30 | 56.7% | 63.3% | +6.7 pp |
| 56 | Boat tailed Grackle | 30 | 53.3% | 60.0% | +6.7 pp |
| 57 | Rusty Blackbird | 30 | 53.3% | 60.0% | +6.7 pp |
| 58 | Rufous Hummingbird | 30 | 60.0% | 66.7% | +6.7 pp |
| 59 | Vermilion Flycatcher | 30 | 83.3% | 90.0% | +6.7 pp |
| 60 | Blue Jay | 30 | 86.7% | 93.3% | +6.7 pp |
| 61 | Nighthawk | 30 | 83.3% | 90.0% | +6.7 pp |
| 62 | Great Grey Shrike | 30 | 60.0% | 66.7% | +6.7 pp |
| 63 | White Pelican | 20 | 95.0% | 100.0% | +5.0 pp |
| 64 | Red faced Cormorant | 22 | 81.8% | 86.4% | +4.5 pp |
| 65 | Red legged Kittiwake | 23 | 65.2% | 69.6% | +4.3 pp |
| 66 | Swainson Warbler | 26 | 65.4% | 69.2% | +3.8 pp |
| 67 | Green Jay | 27 | 88.9% | 92.6% | +3.7 pp |
| 68 | Lazuli Bunting | 28 | 85.7% | 89.3% | +3.6 pp |
| 69 | Painted Bunting | 28 | 89.3% | 92.9% | +3.6 pp |
| 70 | Sooty Albatross | 28 | 71.4% | 75.0% | +3.6 pp |
| 71 | Brandt Cormorant | 29 | 58.6% | 62.1% | +3.4 pp |
| 72 | Black throated Blue Warbler | 29 | 93.1% | 96.6% | +3.4 pp |
| 73 | Brown Creeper | 29 | 93.1% | 96.6% | +3.4 pp |
| 74 | Gray crowned Rosy Finch | 29 | 75.9% | 79.3% | +3.4 pp |
| 75 | Yellow throated Vireo | 29 | 37.9% | 41.4% | +3.4 pp |
| 76 | Yellow billed Cuckoo | 29 | 62.1% | 65.5% | +3.4 pp |
| 77 | Field Sparrow | 29 | 55.2% | 58.6% | +3.4 pp |
| 78 | Kentucky Warbler | 29 | 44.8% | 48.3% | +3.4 pp |
| 79 | Orchard Oriole | 29 | 69.0% | 72.4% | +3.4 pp |
| 80 | Least Tern | 30 | 73.3% | 76.7% | +3.3 pp |
| 81 | Red winged Blackbird | 30 | 80.0% | 83.3% | +3.3 pp |
| 82 | Hooded Oriole | 30 | 66.7% | 70.0% | +3.3 pp |
| 83 | Anna Hummingbird | 30 | 73.3% | 76.7% | +3.3 pp |
| 84 | Pied Kingfisher | 30 | 93.3% | 96.7% | +3.3 pp |
| 85 | Red eyed Vireo | 30 | 56.7% | 60.0% | +3.3 pp |
| 86 | Song Sparrow | 30 | 56.7% | 60.0% | +3.3 pp |
| 87 | Warbling Vireo | 30 | 50.0% | 53.3% | +3.3 pp |
| 88 | Orange crowned Warbler | 30 | 56.7% | 60.0% | +3.3 pp |
| 89 | Western Wood Pewee | 30 | 33.3% | 36.7% | +3.3 pp |
| 90 | Common Raven | 30 | 46.7% | 50.0% | +3.3 pp |
| 91 | Shiny Cowbird | 30 | 46.7% | 50.0% | +3.3 pp |
| 92 | House Wren | 30 | 46.7% | 50.0% | +3.3 pp |
| 93 | Loggerhead Shrike | 30 | 70.0% | 73.3% | +3.3 pp |
| 94 | Brown Pelican | 30 | 96.7% | 100.0% | +3.3 pp |
| 95 | American Redstart | 30 | 86.7% | 90.0% | +3.3 pp |
| 96 | Blue Grosbeak | 30 | 76.7% | 80.0% | +3.3 pp |
| 97 | Eared Grebe | 30 | 53.3% | 56.7% | +3.3 pp |
| 98 | Pacific Loon | 30 | 83.3% | 86.7% | +3.3 pp |
| 99 | Common Yellowthroat | 30 | 76.7% | 80.0% | +3.3 pp |
| 100 | Clark Nutcracker | 30 | 96.7% | 100.0% | +3.3 pp |
| 101 | Western Meadowlark | 30 | 83.3% | 86.7% | +3.3 pp |
| 102 | Bronzed Cowbird | 30 | 60.0% | 63.3% | +3.3 pp |
| 103 | Northern Flicker | 30 | 96.7% | 100.0% | +3.3 pp |
| 104 | Prothonotary Warbler | 30 | 86.7% | 90.0% | +3.3 pp |
| 105 | Bohemian Waxwing | 30 | 76.7% | 80.0% | +3.3 pp |
| 106 | Cedar Waxwing | 30 | 86.7% | 90.0% | +3.3 pp |
| 107 | Downy Woodpecker | 30 | 76.7% | 80.0% | +3.3 pp |
| 108 | Cape May Warbler | 30 | 76.7% | 80.0% | +3.3 pp |
| 109 | Cerulean Warbler | 30 | 86.7% | 90.0% | +3.3 pp |
| 110 | Nashville Warbler | 30 | 60.0% | 63.3% | +3.3 pp |
| 111 | Cactus Wren | 30 | 90.0% | 93.3% | +3.3 pp |
| 112 | Tree Swallow | 30 | 70.0% | 73.3% | +3.3 pp |
| 113 | Rock Wren | 30 | 83.3% | 86.7% | +3.3 pp |
| 114 | Carolina Wren | 30 | 70.0% | 73.3% | +3.3 pp |
| 115 | Scarlet Tanager | 30 | 83.3% | 86.7% | +3.3 pp |
| 116 | Mallard | 30 | 86.7% | 90.0% | +3.3 pp |
| 117 | White crowned Sparrow | 30 | 83.3% | 86.7% | +3.3 pp |
| 118 | Cape Glossy Starling | 30 | 86.7% | 90.0% | +3.3 pp |
| 119 | Scissor tailed Flycatcher | 30 | 83.3% | 83.3% | +0.0 pp |
| 120 | Frigatebird | 30 | 90.0% | 90.0% | +0.0 pp |
| 121 | Chestnut sided Warbler | 30 | 56.7% | 56.7% | +0.0 pp |
| 122 | Blue winged Warbler | 30 | 66.7% | 66.7% | +0.0 pp |
| 123 | Black capped Vireo | 21 | 81.0% | 81.0% | +0.0 pp |
| 124 | Blue headed Vireo | 30 | 70.0% | 70.0% | +0.0 pp |
| 125 | Red headed Woodpecker | 30 | 80.0% | 80.0% | +0.0 pp |
| 126 | Pileated Woodpecker | 30 | 96.7% | 96.7% | +0.0 pp |
| 127 | Northern Waterthrush | 30 | 86.7% | 86.7% | +0.0 pp |
| 128 | Prairie Warbler | 30 | 83.3% | 83.3% | +0.0 pp |
| 129 | Elegant Tern | 30 | 23.3% | 23.3% | +0.0 pp |
| 130 | Bay breasted Warbler | 30 | 86.7% | 86.7% | +0.0 pp |
| 131 | Philadelphia Vireo | 29 | 44.8% | 44.8% | +0.0 pp |
| 132 | Tree Sparrow | 30 | 40.0% | 40.0% | +0.0 pp |
| 133 | Brown Thrasher | 29 | 86.2% | 86.2% | +0.0 pp |
| 134 | Summer Tanager | 30 | 93.3% | 93.3% | +0.0 pp |
| 135 | Cliff Swallow | 30 | 66.7% | 66.7% | +0.0 pp |
| 136 | Green tailed Towhee | 30 | 83.3% | 83.3% | +0.0 pp |
| 137 | Groove billed Ani | 30 | 90.0% | 90.0% | +0.0 pp |
| 138 | Least Auklet | 11 | 90.9% | 90.9% | +0.0 pp |
| 139 | Parakeet Auklet | 23 | 82.6% | 82.6% | +0.0 pp |
| 140 | Rhinoceros Auklet | 18 | 66.7% | 66.7% | +0.0 pp |
| 141 | Spotted Catbird | 15 | 100.0% | 100.0% | +0.0 pp |
| 142 | Yellow headed Blackbird | 26 | 96.2% | 96.2% | +0.0 pp |
| 143 | Cardinal | 27 | 96.3% | 96.3% | +0.0 pp |
| 144 | Great Crested Flycatcher | 30 | 63.3% | 63.3% | +0.0 pp |
| 145 | Purple Finch | 30 | 86.7% | 86.7% | +0.0 pp |
| 146 | Hooded Merganser | 30 | 80.0% | 80.0% | +0.0 pp |
| 147 | Baltimore Oriole | 30 | 80.0% | 80.0% | +0.0 pp |
| 148 | Red breasted Merganser | 30 | 86.7% | 86.7% | +0.0 pp |
| 149 | Ring billed Gull | 30 | 40.0% | 40.0% | +0.0 pp |
| 150 | Yellow bellied Flycatcher | 29 | 31.0% | 31.0% | +0.0 pp |
| 151 | Long tailed Jaeger | 30 | 40.0% | 40.0% | +0.0 pp |
| 152 | Rose breasted Grosbeak | 30 | 96.7% | 96.7% | +0.0 pp |
| 153 | Nelson Sharp tailed Sparrow | 30 | 43.3% | 43.3% | +0.0 pp |
| 154 | Grasshopper Sparrow | 30 | 56.7% | 56.7% | +0.0 pp |
| 155 | Savannah Sparrow | 30 | 63.3% | 63.3% | +0.0 pp |
| 156 | White necked Raven | 30 | 73.3% | 73.3% | +0.0 pp |
| 157 | Scott Oriole | 30 | 76.7% | 76.7% | +0.0 pp |
| 158 | Fox Sparrow | 30 | 76.7% | 76.7% | +0.0 pp |
| 159 | Ruby throated Hummingbird | 30 | 66.7% | 66.7% | +0.0 pp |
| 160 | Slaty backed Gull | 20 | 35.0% | 35.0% | +0.0 pp |
| 161 | Belted Kingfisher | 30 | 86.7% | 86.7% | +0.0 pp |
| 162 | Western Gull | 30 | 50.0% | 50.0% | +0.0 pp |
| 163 | White breasted Kingfisher | 30 | 93.3% | 93.3% | +0.0 pp |
| 164 | Green Violetear | 30 | 100.0% | 100.0% | +0.0 pp |
| 165 | Horned Lark | 30 | 86.7% | 86.7% | +0.0 pp |
| 166 | White breasted Nuthatch | 30 | 93.3% | 90.0% | -3.3 pp |
| 167 | Pied billed Grebe | 30 | 93.3% | 90.0% | -3.3 pp |
| 168 | Black and white Warbler | 30 | 100.0% | 96.7% | -3.3 pp |
| 169 | Harris Sparrow | 30 | 80.0% | 76.7% | -3.3 pp |
| 170 | Heermann Gull | 30 | 93.3% | 90.0% | -3.3 pp |
| 171 | Forsters Tern | 30 | 36.7% | 33.3% | -3.3 pp |
| 172 | White eyed Vireo | 30 | 60.0% | 56.7% | -3.3 pp |
| 173 | Red bellied Woodpecker | 30 | 96.7% | 93.3% | -3.3 pp |
| 174 | Least Flycatcher | 29 | 37.9% | 34.5% | -3.4 pp |
| 175 | Le Conte Sparrow | 29 | 55.2% | 51.7% | -3.4 pp |
| 176 | Worm eating Warbler | 29 | 79.3% | 75.9% | -3.4 pp |
| 177 | Brewer Blackbird | 29 | 44.8% | 41.4% | -3.4 pp |
| 178 | Magnolia Warbler | 29 | 89.7% | 86.2% | -3.4 pp |
| 179 | Pomarine Jaeger | 30 | 60.0% | 53.3% | -6.7 pp |
| 180 | Pelagic Cormorant | 30 | 60.0% | 53.3% | -6.7 pp |
| 181 | Olive sided Flycatcher | 30 | 53.3% | 46.7% | -6.7 pp |
| 182 | Mourning Warbler | 30 | 70.0% | 63.3% | -6.7 pp |
| 183 | Black throated Sparrow | 30 | 83.3% | 76.7% | -6.7 pp |
| 184 | Artic Tern | 29 | 75.9% | 69.0% | -6.9 pp |
| 185 | Glaucous winged Gull | 29 | 44.8% | 37.9% | -6.9 pp |
| 186 | Crested Auklet | 14 | 92.9% | 85.7% | -7.1 pp |
| 187 | Chuck will Widow | 26 | 73.1% | 65.4% | -7.7 pp |
| 188 | Florida Jay | 30 | 93.3% | 83.3% | -10.0 pp |
| 189 | Green Kingfisher | 30 | 66.7% | 56.7% | -10.0 pp |
| 190 | Baird Sparrow | 20 | 75.0% | 65.0% | -10.0 pp |
| 191 | Seaside Sparrow | 30 | 80.0% | 70.0% | -10.0 pp |
| 192 | Wilson Warbler | 30 | 70.0% | 60.0% | -10.0 pp |
| 193 | Clay colored Sparrow | 29 | 44.8% | 34.5% | -10.3 pp |
| 194 | Lincoln Sparrow | 29 | 62.1% | 51.7% | -10.3 pp |
| 195 | Bank Swallow | 30 | 60.0% | 46.7% | -13.3 pp |
| 196 | Sayornis | 30 | 66.7% | 50.0% | -16.7 pp |
| 197 | Bewick Wren | 30 | 63.3% | 46.7% | -16.7 pp |
| 198 | Geococcyx | 30 | 90.0% | 73.3% | -16.7 pp |
| 199 | Whip poor Will | 19 | 68.4% | 42.1% | -26.3 pp |
| 200 | Red cockaded Woodpecker | 29 | 89.7% | 58.6% | -31.0 pp |

</details>

## Analytical Commentary & Evidence (Lab 03 Section 3.3.3)

![Per-Class Gains and Failures](../../figures/cub200_per_class_gains_and_failures.png)

### 1. Which Classes Benefit vs. Struggle Across All 200 Species
Evaluating `clip-ViT-B-32` on the 5,794-image `CUB-200-2011` test split ($k = 16$, `seed = 42`, `C = 100.0`, `alpha = 0.25`, `beta = 10.0`) shows that blending few-shot linear probe logits with scaled zero-shot cosine priors (`Mix`) improved accuracy on **118 / 200 species (59.0%)**, left **47 / 200 (23.5%)** unchanged, and degraded on **35 / 200 (17.5%)** relative to the Linear Probe baseline:

- **Classes helped most by adaptation:** Species with distinctive silhouettes or bold plumage contrasts gained between `+13.8 pp` and `+30.0 pp`, led by *Northern Fulmar* (`46.7% -> 76.7%`, `+30.0 pp`), *American Three-toed Woodpecker* (`75.0% -> 95.0%`, `+20.0 pp`), *Acadian Flycatcher* (`34.5% -> 51.7%`, `+17.2 pp`), *Black Tern* (`60.0% -> 76.7%`, `+16.7 pp`), and *Pigeon Guillemot* (`67.9% -> 82.1%`, `+14.3 pp`).
- **Persistent fine-grained failures & negative transfer:** Closely related sibling species within dense genera—such as *Elegant Tern* (`23.3%`), *Common Tern* (`30.0%`), *Yellow-bellied Flycatcher* (`31.0%`), and *Clay-colored Sparrow* (`44.8% -> 34.5%`, `-10.3 pp`)—remain constrained by `clip-ViT-B-32`'s $224 \times 224$ ($32 \times 32$ patch) spatial resolution blurring subtle bill proportions and wing-bar markings, while archaic/Latin names such as *Whip-poor-Will* and *Sayornis* still incur moderate regressions when noisy zero-shot priors override strong linear-probe boundaries.

![Qualitative Error Grid](../../figures/cub200_error_analysis_grid.png)

### 2. Qualitative Error Taxonomy (16 Representative Test Cases)
1. **Fine-grained intra-genus confusion (Row 1):** Both models identify the correct avian family but confuse morphologically close congeners—for example, *Downy Woodpecker* (`192.Downy_Woodpecker/Downy_Woodpecker_0098_184567`) predicted as *American Three-toed Woodpecker*, *Ring-billed Gull* (`064.Ring_billed_Gull/Ring_Billed_Gull_0013_50180`) predicted as *California Gull*, *Heermann Gull* (`061.Heermann_Gull/Heermann_Gull_0034_45693`) predicted as *California Gull* by `Mix`, and *Bohemian Waxwing* (`185.Bohemian_Waxwing/Bohemian_Waxwing_0101_796653`) confused with *Cedar Waxwing*.
2. **Background and habitat spurious correlations (Row 2):** Small subjects surrounded by dominant scenery trigger habitat-driven errors—such as *Bank Swallow* (`135.Bank_Swallow/Bank_Swallow_0034_129496`) perched in sunlit leaves misclassified as *Sayornis* (Baseline) / *Least Flycatcher* (`Mix`), *Black-throated Sparrow* (`114.Black_throated_Sparrow/Black_Throated_Sparrow_0051_107217`) on rocky desert ground predicted as *Rock Wren* by `Mix`, and *Horned Grebe* (`051.Horned_Grebe/Horned_Grebe_0014_34968`) in flight over water predicted as *Pomarine Jaeger* / *Hooded Merganser*.
3. **Occlusion, extreme pose, and plumage/size ambiguity (Row 3):** Distant or non-canonical viewpoints cause consensus errors across both models: *Common Raven* (`107.Common_Raven/Common_Raven_0077_101349`) and *Fish Crow* (`030.Fish_Crow/Fish_Crow_0071_25155`) are mutually confused when scale cues are absent; *Tropical Kingbird* (`077.Tropical_Kingbird/Tropical_Kingbird_0027_69735`) partially obscured behind twigs is predicted as *Canada Warbler*; and *Seaside Sparrow* (`128.Seaside_Sparrow/Seaside_Sparrow_0037_796531`) crouched in dark marsh debris is misclassified as *Rhinoceros Auklet*.
4. **Baseline errors recovered by `Mix` (Row 4):** Blending zero-shot text priors with few-shot visual prototypes regularizes low-shot overfitting on *Blue Grosbeak* (`054.Blue_Grosbeak/Blue_Grosbeak_0027_36703`, Baseline: *Orchard Oriole*), *Ring-billed Gull* (`064.Ring_billed_Gull/Ring_Billed_Gull_0104_52614`, Baseline: *White Pelican*), *White-throated Sparrow* (`133.White_throated_Sparrow/White_Throated_Sparrow_0038_128853`, Baseline: *White-crowned Sparrow*), and *American Goldfinch* (`047.American_Goldfinch/American_Goldfinch_0131_32911`, Baseline: *Magnolia Warbler*).

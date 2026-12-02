# CUB-200-2011 Error Analysis Summary (R23)

- **Classes improved ($\Delta > 0$):** 110 / 200
- **Classes unchanged ($\Delta = 0$):** 35 / 200
- **Classes degraded ($\Delta < 0$):** 55 / 200

## Top-8 Most Improved Species
| Species | Test N | Baseline Acc | Improved (Mix) Acc | Gain |
| :--- | :---: | :---: | :---: | :---: |
| Northern Fulmar | 30 | 50.0% | 80.0% | +30.0 pp |
| Caspian Tern | 30 | 50.0% | 76.7% | +26.7 pp |
| American Crow | 30 | 40.0% | 66.7% | +26.7 pp |
| Mockingbird | 30 | 26.7% | 50.0% | +23.3 pp |
| Rhinoceros Auklet | 18 | 55.6% | 77.8% | +22.2 pp |
| Acadian Flycatcher | 29 | 41.4% | 62.1% | +20.7 pp |
| Sage Thrasher | 30 | 70.0% | 90.0% | +20.0 pp |
| American Pipit | 30 | 53.3% | 73.3% | +20.0 pp |

## Top-8 Hardest / Unimproved Species
| Species | Test N | Baseline Acc | Improved (Mix) Acc | Delta |
| :--- | :---: | :---: | :---: | :---: |
| Whip poor Will | 19 | 68.4% | 5.3% | -63.2 pp |
| Sayornis | 30 | 56.7% | 20.0% | -36.7 pp |
| Clay colored Sparrow | 29 | 44.8% | 20.7% | -24.1 pp |
| Elegant Tern | 30 | 30.0% | 23.3% | -6.7 pp |
| Lincoln Sparrow | 29 | 55.2% | 24.1% | -31.0 pp |
| Slaty backed Gull | 20 | 25.0% | 25.0% | +0.0 pp |
| Forsters Tern | 30 | 36.7% | 26.7% | -10.0 pp |
| Fish Crow | 30 | 30.0% | 26.7% | -3.3 pp |

## 16 Selected Representative Error Cases (`cub200_error_analysis_grid.png`)
| Error Category | Image ID | Ground Truth | Baseline | Mix |
| :--- | :--- | :--- | :--- | :--- |
| 1. Fine-Grained Intra-Genus Confusion | `062.Herring_Gull/Herring_Gull_0045_46845` | Herring Gull | Ivory Gull | Ivory Gull |
| 1. Fine-Grained Intra-Genus Confusion | `192.Downy_Woodpecker/Downy_Woodpecker_0048_184164` | Downy Woodpecker | American Three toed Woodpecker | American Three toed Woodpecker |
| 1. Fine-Grained Intra-Genus Confusion | `064.Ring_billed_Gull/Ring_Billed_Gull_0013_50180` | Ring billed Gull | Ring billed Gull | California Gull |
| 1. Fine-Grained Intra-Genus Confusion | `190.Red_cockaded_Woodpecker/Red_Cockaded_Woodpecker_0013_794740` | Red cockaded Woodpecker | Red cockaded Woodpecker | American Three toed Woodpecker |
| 2. Background / Habitat Spurious Shift | `013.Bobolink/Bobolink_0018_9402` | Bobolink | Seaside Sparrow | Yellow headed Blackbird |
| 2. Background / Habitat Spurious Shift | `135.Bank_Swallow/Bank_Swallow_0029_129751` | Bank Swallow | Bank Swallow | Western Wood Pewee |
| 2. Background / Habitat Spurious Shift | `049.Boat_tailed_Grackle/Boat_Tailed_Grackle_0095_33568` | Boat tailed Grackle | Bank Swallow | Groove billed Ani |
| 2. Background / Habitat Spurious Shift | `111.Loggerhead_Shrike/Loggerhead_Shrike_0002_105195` | Loggerhead Shrike | Yellow billed Cuckoo | Golden winged Warbler |
| 3. Occlusion, Pose & Plumage Shift | `109.American_Redstart/American_Redstart_0044_103433` | American Redstart | Tropical Kingbird | Tropical Kingbird |
| 3. Occlusion, Pose & Plumage Shift | `030.Fish_Crow/Fish_Crow_0067_26124` | Fish Crow | Common Raven | Common Raven |
| 3. Occlusion, Pose & Plumage Shift | `075.Green_Jay/Green_Jay_0089_66075` | Green Jay | Painted Bunting | Painted Bunting |
| 3. Occlusion, Pose & Plumage Shift | `128.Seaside_Sparrow/Seaside_Sparrow_0070_796540` | Seaside Sparrow | Marsh Wren | Marsh Wren |
| 4. Baseline Error Recovered by Mix | `056.Pine_Grosbeak/Pine_Grosbeak_0091_38811` | Pine Grosbeak | Purple Finch | Pine Grosbeak |
| 4. Baseline Error Recovered by Mix | `067.Anna_Hummingbird/Anna_Hummingbird_0086_56495` | Anna Hummingbird | Green Kingfisher | Anna Hummingbird |
| 4. Baseline Error Recovered by Mix | `133.White_throated_Sparrow/White_Throated_Sparrow_0033_129016` | White throated Sparrow | Bewick Wren | White throated Sparrow |
| 4. Baseline Error Recovered by Mix | `048.European_Goldfinch/European_Goldfinch_0085_794682` | European Goldfinch | Harris Sparrow | European Goldfinch |

## Full 200-Species Comparison
<details>
<summary>Click to expand all 200 bird species (sorted by accuracy gain)</summary>

| Rank | Species | Test N | Baseline Acc | Improved (Mix) Acc | Delta |
| :---: | :--- | :---: | :---: | :---: | :---: |
| 1 | Northern Fulmar | 30 | 50.0% | 80.0% | +30.0 pp |
| 2 | Caspian Tern | 30 | 50.0% | 76.7% | +26.7 pp |
| 3 | American Crow | 30 | 40.0% | 66.7% | +26.7 pp |
| 4 | Mockingbird | 30 | 26.7% | 50.0% | +23.3 pp |
| 5 | Rhinoceros Auklet | 18 | 55.6% | 77.8% | +22.2 pp |
| 6 | Acadian Flycatcher | 29 | 41.4% | 62.1% | +20.7 pp |
| 7 | Sage Thrasher | 30 | 70.0% | 90.0% | +20.0 pp |
| 8 | American Pipit | 30 | 53.3% | 73.3% | +20.0 pp |
| 9 | Pigeon Guillemot | 28 | 60.7% | 78.6% | +17.9 pp |
| 10 | Gray Kingbird | 29 | 75.9% | 93.1% | +17.2 pp |
| 11 | Hooded Oriole | 30 | 66.7% | 83.3% | +16.7 pp |
| 12 | Vesper Sparrow | 30 | 36.7% | 53.3% | +16.7 pp |
| 13 | Henslow Sparrow | 30 | 60.0% | 76.7% | +16.7 pp |
| 14 | California Gull | 30 | 33.3% | 50.0% | +16.7 pp |
| 15 | Chipping Sparrow | 30 | 26.7% | 43.3% | +16.7 pp |
| 16 | Black footed Albatross | 30 | 56.7% | 73.3% | +16.7 pp |
| 17 | Canada Warbler | 30 | 46.7% | 63.3% | +16.7 pp |
| 18 | Pine Warbler | 30 | 43.3% | 60.0% | +16.7 pp |
| 19 | Palm Warbler | 30 | 43.3% | 60.0% | +16.7 pp |
| 20 | Gray Catbird | 29 | 79.3% | 93.1% | +13.8 pp |
| 21 | Marsh Wren | 30 | 66.7% | 80.0% | +13.3 pp |
| 22 | Pine Grosbeak | 30 | 73.3% | 86.7% | +13.3 pp |
| 23 | Cape May Warbler | 30 | 70.0% | 83.3% | +13.3 pp |
| 24 | Yellow Warbler | 30 | 76.7% | 90.0% | +13.3 pp |
| 25 | Rufous Hummingbird | 30 | 60.0% | 73.3% | +13.3 pp |
| 26 | Ivory Gull | 30 | 80.0% | 93.3% | +13.3 pp |
| 27 | Brown Thrasher | 29 | 79.3% | 89.7% | +10.3 pp |
| 28 | Evening Grosbeak | 30 | 73.3% | 83.3% | +10.0 pp |
| 29 | Barn Swallow | 30 | 70.0% | 80.0% | +10.0 pp |
| 30 | American Three toed Woodpecker | 20 | 80.0% | 90.0% | +10.0 pp |
| 31 | Tree Swallow | 30 | 70.0% | 80.0% | +10.0 pp |
| 32 | White throated Sparrow | 30 | 63.3% | 73.3% | +10.0 pp |
| 33 | Horned Puffin | 30 | 90.0% | 100.0% | +10.0 pp |
| 34 | Tropical Kingbird | 30 | 80.0% | 90.0% | +10.0 pp |
| 35 | Nighthawk | 30 | 80.0% | 90.0% | +10.0 pp |
| 36 | Shiny Cowbird | 30 | 43.3% | 53.3% | +10.0 pp |
| 37 | Rusty Blackbird | 30 | 50.0% | 60.0% | +10.0 pp |
| 38 | Anna Hummingbird | 30 | 63.3% | 73.3% | +10.0 pp |
| 39 | Prothonotary Warbler | 30 | 80.0% | 90.0% | +10.0 pp |
| 40 | Black Tern | 30 | 50.0% | 60.0% | +10.0 pp |
| 41 | Belted Kingfisher | 30 | 80.0% | 90.0% | +10.0 pp |
| 42 | White Pelican | 20 | 90.0% | 100.0% | +10.0 pp |
| 43 | Gadwall | 30 | 83.3% | 93.3% | +10.0 pp |
| 44 | Indigo Bunting | 30 | 83.3% | 93.3% | +10.0 pp |
| 45 | Red legged Kittiwake | 23 | 65.2% | 73.9% | +8.7 pp |
| 46 | Painted Bunting | 28 | 85.7% | 92.9% | +7.1 pp |
| 47 | Golden winged Warbler | 29 | 72.4% | 79.3% | +6.9 pp |
| 48 | Field Sparrow | 29 | 55.2% | 62.1% | +6.9 pp |
| 49 | Brewer Sparrow | 29 | 48.3% | 55.2% | +6.9 pp |
| 50 | Prairie Warbler | 30 | 70.0% | 76.7% | +6.7 pp |
| 51 | Common Yellowthroat | 30 | 76.7% | 83.3% | +6.7 pp |
| 52 | Bohemian Waxwing | 30 | 76.7% | 83.3% | +6.7 pp |
| 53 | Winter Wren | 30 | 76.7% | 83.3% | +6.7 pp |
| 54 | Western Meadowlark | 30 | 90.0% | 96.7% | +6.7 pp |
| 55 | Baltimore Oriole | 30 | 73.3% | 80.0% | +6.7 pp |
| 56 | Ovenbird | 30 | 76.7% | 83.3% | +6.7 pp |
| 57 | Northern Flicker | 30 | 93.3% | 100.0% | +6.7 pp |
| 58 | Western Grebe | 30 | 93.3% | 100.0% | +6.7 pp |
| 59 | Eastern Towhee | 30 | 73.3% | 80.0% | +6.7 pp |
| 60 | Laysan Albatross | 30 | 70.0% | 76.7% | +6.7 pp |
| 61 | Western Wood Pewee | 30 | 36.7% | 43.3% | +6.7 pp |
| 62 | Blue headed Vireo | 30 | 56.7% | 63.3% | +6.7 pp |
| 63 | Boat tailed Grackle | 30 | 53.3% | 60.0% | +6.7 pp |
| 64 | Long tailed Jaeger | 30 | 40.0% | 46.7% | +6.7 pp |
| 65 | Warbling Vireo | 30 | 50.0% | 56.7% | +6.7 pp |
| 66 | Scissor tailed Flycatcher | 30 | 83.3% | 90.0% | +6.7 pp |
| 67 | Green tailed Towhee | 30 | 83.3% | 90.0% | +6.7 pp |
| 68 | Savannah Sparrow | 30 | 60.0% | 66.7% | +6.7 pp |
| 69 | House Sparrow | 30 | 60.0% | 66.7% | +6.7 pp |
| 70 | Song Sparrow | 30 | 60.0% | 66.7% | +6.7 pp |
| 71 | Black capped Vireo | 21 | 81.0% | 85.7% | +4.8 pp |
| 72 | Parakeet Auklet | 23 | 78.3% | 82.6% | +4.3 pp |
| 73 | Mangrove Cuckoo | 23 | 78.3% | 82.6% | +4.3 pp |
| 74 | Yellow headed Blackbird | 26 | 96.2% | 100.0% | +3.8 pp |
| 75 | Cardinal | 27 | 92.6% | 96.3% | +3.7 pp |
| 76 | Green Jay | 27 | 85.2% | 88.9% | +3.7 pp |
| 77 | Lazuli Bunting | 28 | 85.7% | 89.3% | +3.6 pp |
| 78 | Black throated Blue Warbler | 29 | 93.1% | 96.6% | +3.4 pp |
| 79 | Yellow billed Cuckoo | 29 | 65.5% | 69.0% | +3.4 pp |
| 80 | Le Conte Sparrow | 29 | 55.2% | 58.6% | +3.4 pp |
| 81 | Magnolia Warbler | 29 | 82.8% | 86.2% | +3.4 pp |
| 82 | Pied Kingfisher | 30 | 93.3% | 96.7% | +3.3 pp |
| 83 | Pacific Loon | 30 | 80.0% | 83.3% | +3.3 pp |
| 84 | Scarlet Tanager | 30 | 80.0% | 83.3% | +3.3 pp |
| 85 | White necked Raven | 30 | 73.3% | 76.7% | +3.3 pp |
| 86 | Bobolink | 30 | 80.0% | 83.3% | +3.3 pp |
| 87 | Vermilion Flycatcher | 30 | 80.0% | 83.3% | +3.3 pp |
| 88 | Black billed Cuckoo | 30 | 66.7% | 70.0% | +3.3 pp |
| 89 | Hooded Merganser | 30 | 80.0% | 83.3% | +3.3 pp |
| 90 | Herring Gull | 30 | 23.3% | 26.7% | +3.3 pp |
| 91 | Tree Sparrow | 30 | 36.7% | 40.0% | +3.3 pp |
| 92 | Common Tern | 30 | 23.3% | 26.7% | +3.3 pp |
| 93 | Grasshopper Sparrow | 30 | 40.0% | 43.3% | +3.3 pp |
| 94 | Horned Grebe | 30 | 76.7% | 80.0% | +3.3 pp |
| 95 | Ruby throated Hummingbird | 30 | 70.0% | 73.3% | +3.3 pp |
| 96 | Dark eyed Junco | 30 | 86.7% | 90.0% | +3.3 pp |
| 97 | Clark Nutcracker | 30 | 96.7% | 100.0% | +3.3 pp |
| 98 | Frigatebird | 30 | 86.7% | 90.0% | +3.3 pp |
| 99 | Purple Finch | 30 | 86.7% | 90.0% | +3.3 pp |
| 100 | European Goldfinch | 30 | 96.7% | 100.0% | +3.3 pp |
| 101 | Blue Jay | 30 | 90.0% | 93.3% | +3.3 pp |
| 102 | Horned Lark | 30 | 86.7% | 90.0% | +3.3 pp |
| 103 | Scott Oriole | 30 | 76.7% | 80.0% | +3.3 pp |
| 104 | Brown Pelican | 30 | 96.7% | 100.0% | +3.3 pp |
| 105 | Rock Wren | 30 | 86.7% | 90.0% | +3.3 pp |
| 106 | Chestnut sided Warbler | 30 | 60.0% | 63.3% | +3.3 pp |
| 107 | Cedar Waxwing | 30 | 90.0% | 93.3% | +3.3 pp |
| 108 | Nashville Warbler | 30 | 63.3% | 66.7% | +3.3 pp |
| 109 | Cactus Wren | 30 | 90.0% | 93.3% | +3.3 pp |
| 110 | Downy Woodpecker | 30 | 76.7% | 80.0% | +3.3 pp |
| 111 | Red headed Woodpecker | 30 | 80.0% | 80.0% | +0.0 pp |
| 112 | House Wren | 30 | 56.7% | 56.7% | +0.0 pp |
| 113 | Carolina Wren | 30 | 73.3% | 73.3% | +0.0 pp |
| 114 | Eared Grebe | 30 | 50.0% | 50.0% | +0.0 pp |
| 115 | Ring billed Gull | 30 | 33.3% | 33.3% | +0.0 pp |
| 116 | Blue Grosbeak | 30 | 80.0% | 80.0% | +0.0 pp |
| 117 | Groove billed Ani | 30 | 90.0% | 90.0% | +0.0 pp |
| 118 | Pelagic Cormorant | 30 | 46.7% | 46.7% | +0.0 pp |
| 119 | Sooty Albatross | 28 | 71.4% | 71.4% | +0.0 pp |
| 120 | Red winged Blackbird | 30 | 83.3% | 83.3% | +0.0 pp |
| 121 | White breasted Kingfisher | 30 | 93.3% | 93.3% | +0.0 pp |
| 122 | Mallard | 30 | 90.0% | 90.0% | +0.0 pp |
| 123 | Red breasted Merganser | 30 | 80.0% | 80.0% | +0.0 pp |
| 124 | Pileated Woodpecker | 30 | 96.7% | 96.7% | +0.0 pp |
| 125 | Swainson Warbler | 26 | 65.4% | 65.4% | +0.0 pp |
| 126 | Tennessee Warbler | 29 | 31.0% | 31.0% | +0.0 pp |
| 127 | Myrtle Warbler | 30 | 66.7% | 66.7% | +0.0 pp |
| 128 | Cerulean Warbler | 30 | 90.0% | 90.0% | +0.0 pp |
| 129 | Philadelphia Vireo | 29 | 44.8% | 44.8% | +0.0 pp |
| 130 | Least Tern | 30 | 76.7% | 76.7% | +0.0 pp |
| 131 | Cape Glossy Starling | 30 | 90.0% | 90.0% | +0.0 pp |
| 132 | White crowned Sparrow | 30 | 83.3% | 83.3% | +0.0 pp |
| 133 | Cliff Swallow | 30 | 63.3% | 63.3% | +0.0 pp |
| 134 | Summer Tanager | 30 | 93.3% | 93.3% | +0.0 pp |
| 135 | Red eyed Vireo | 30 | 63.3% | 63.3% | +0.0 pp |
| 136 | Hooded Warbler | 30 | 56.7% | 56.7% | +0.0 pp |
| 137 | Olive sided Flycatcher | 30 | 56.7% | 56.7% | +0.0 pp |
| 138 | Least Auklet | 11 | 90.9% | 90.9% | +0.0 pp |
| 139 | Spotted Catbird | 15 | 100.0% | 100.0% | +0.0 pp |
| 140 | Rose breasted Grosbeak | 30 | 96.7% | 96.7% | +0.0 pp |
| 141 | American Redstart | 30 | 90.0% | 90.0% | +0.0 pp |
| 142 | Loggerhead Shrike | 30 | 76.7% | 76.7% | +0.0 pp |
| 143 | Green Violetear | 30 | 100.0% | 100.0% | +0.0 pp |
| 144 | Slaty backed Gull | 20 | 25.0% | 25.0% | +0.0 pp |
| 145 | Brown Creeper | 29 | 96.6% | 96.6% | +0.0 pp |
| 146 | Northern Waterthrush | 30 | 93.3% | 90.0% | -3.3 pp |
| 147 | Black and white Warbler | 30 | 100.0% | 96.7% | -3.3 pp |
| 148 | Louisiana Waterthrush | 30 | 86.7% | 83.3% | -3.3 pp |
| 149 | Pied billed Grebe | 30 | 90.0% | 86.7% | -3.3 pp |
| 150 | White breasted Nuthatch | 30 | 93.3% | 90.0% | -3.3 pp |
| 151 | Fox Sparrow | 30 | 80.0% | 76.7% | -3.3 pp |
| 152 | Ringed Kingfisher | 30 | 73.3% | 70.0% | -3.3 pp |
| 153 | Fish Crow | 30 | 30.0% | 26.7% | -3.3 pp |
| 154 | Common Raven | 30 | 50.0% | 46.7% | -3.3 pp |
| 155 | American Goldfinch | 30 | 96.7% | 93.3% | -3.3 pp |
| 156 | Seaside Sparrow | 30 | 70.0% | 66.7% | -3.3 pp |
| 157 | Red bellied Woodpecker | 30 | 96.7% | 93.3% | -3.3 pp |
| 158 | Yellow throated Vireo | 29 | 48.3% | 44.8% | -3.4 pp |
| 159 | Least Flycatcher | 29 | 41.4% | 37.9% | -3.4 pp |
| 160 | Gray crowned Rosy Finch | 29 | 75.9% | 72.4% | -3.4 pp |
| 161 | Brewer Blackbird | 29 | 41.4% | 37.9% | -3.4 pp |
| 162 | Red faced Cormorant | 22 | 86.4% | 81.8% | -4.5 pp |
| 163 | Harris Sparrow | 30 | 66.7% | 60.0% | -6.7 pp |
| 164 | Heermann Gull | 30 | 93.3% | 86.7% | -6.7 pp |
| 165 | Green Kingfisher | 30 | 60.0% | 53.3% | -6.7 pp |
| 166 | Western Gull | 30 | 63.3% | 56.7% | -6.7 pp |
| 167 | Elegant Tern | 30 | 30.0% | 23.3% | -6.7 pp |
| 168 | Mourning Warbler | 30 | 70.0% | 63.3% | -6.7 pp |
| 169 | Great Grey Shrike | 30 | 70.0% | 63.3% | -6.7 pp |
| 170 | Orange crowned Warbler | 30 | 53.3% | 46.7% | -6.7 pp |
| 171 | Kentucky Warbler | 29 | 58.6% | 51.7% | -6.9 pp |
| 172 | Glaucous winged Gull | 29 | 37.9% | 31.0% | -6.9 pp |
| 173 | Artic Tern | 29 | 79.3% | 72.4% | -6.9 pp |
| 174 | Orchard Oriole | 29 | 65.5% | 58.6% | -6.9 pp |
| 175 | Brandt Cormorant | 29 | 65.5% | 58.6% | -6.9 pp |
| 176 | Chuck will Widow | 26 | 65.4% | 57.7% | -7.7 pp |
| 177 | Wilson Warbler | 30 | 66.7% | 56.7% | -10.0 pp |
| 178 | Forsters Tern | 30 | 36.7% | 26.7% | -10.0 pp |
| 179 | Bank Swallow | 30 | 53.3% | 43.3% | -10.0 pp |
| 180 | Nelson Sharp tailed Sparrow | 30 | 46.7% | 36.7% | -10.0 pp |
| 181 | Bay breasted Warbler | 30 | 83.3% | 73.3% | -10.0 pp |
| 182 | Yellow breasted Chat | 29 | 55.2% | 44.8% | -10.3 pp |
| 183 | Yellow bellied Flycatcher | 29 | 37.9% | 27.6% | -10.3 pp |
| 184 | Worm eating Warbler | 29 | 82.8% | 72.4% | -10.3 pp |
| 185 | Great Crested Flycatcher | 30 | 53.3% | 40.0% | -13.3 pp |
| 186 | Black throated Sparrow | 30 | 83.3% | 70.0% | -13.3 pp |
| 187 | Crested Auklet | 14 | 92.9% | 78.6% | -14.3 pp |
| 188 | Bronzed Cowbird | 30 | 66.7% | 50.0% | -16.7 pp |
| 189 | Blue winged Warbler | 30 | 56.7% | 40.0% | -16.7 pp |
| 190 | White eyed Vireo | 30 | 63.3% | 46.7% | -16.7 pp |
| 191 | Geococcyx | 30 | 90.0% | 70.0% | -20.0 pp |
| 192 | Pomarine Jaeger | 30 | 56.7% | 36.7% | -20.0 pp |
| 193 | Florida Jay | 30 | 93.3% | 73.3% | -20.0 pp |
| 194 | Bewick Wren | 30 | 63.3% | 40.0% | -23.3 pp |
| 195 | Clay colored Sparrow | 29 | 44.8% | 20.7% | -24.1 pp |
| 196 | Baird Sparrow | 20 | 75.0% | 45.0% | -30.0 pp |
| 197 | Lincoln Sparrow | 29 | 55.2% | 24.1% | -31.0 pp |
| 198 | Sayornis | 30 | 56.7% | 20.0% | -36.7 pp |
| 199 | Red cockaded Woodpecker | 29 | 79.3% | 31.0% | -48.3 pp |
| 200 | Whip poor Will | 19 | 68.4% | 5.3% | -63.2 pp |

</details>

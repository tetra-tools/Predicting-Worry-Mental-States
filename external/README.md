# Input regions

`roi_labels.csv` lists the 481 regions expected by the model, in the order of its input columns.

| Columns | Atlas | Regions |
|---|---|---|
| 1-400 | Schaefer-2018, 400 parcels, 7 networks ([CBIG](https://github.com/ThomasYeoLab/CBIG), MIT License) | cortex |
| 401-481 | AAL3 ([GIN](https://www.gin.cnrs.fr/en/tools/aal/)) | subcortical regions, cerebellum, brainstem nuclei |

`name` is the column name used in the project files, `label` the name of the region in its atlas.

The values of the AAL3 volume are not consecutive: extract each region with the index given by
the XML file of the atlas, not with its position in the list.

References: Schaefer A, et al. *Cereb Cortex* 2018;28:3095-3114. Rolls ET, et al. *NeuroImage*
2020;206:116189.

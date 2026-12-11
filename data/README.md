# Reference data

**No data are redistributed with this repository.** All expression matrices, pathway
exports and network files used in the manuscript are publicly available and must be
downloaded from their original sources.

## Expression data

| Source | Accession | How to obtain |
| --- | --- | --- |
| NCBI GEO | see Supplementary Table S1 of the manuscript | `https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=<GSE>` — download the series matrix or the SOFT family file |
| NCBI GEO DataSets | GDS2601, GDS2082, GDS2972 | `https://www.ncbi.nlm.nih.gov/sites/GDSbrowser?acc=<GDS>` |

Place each dataset as one CSV or XLSX file in `normalized_symbols/` (human AD) or
`mice_aging/` (mouse ageing). Each file needs a gene identifier column and a two-group
label, taken either from the sample names (`control`/`AD`, `young`/`old`) or from a
`label` column.

## KEGG pathway

`hsa05010` (Alzheimer disease) is used by the `ppi_kegg` stage. Download the gene list
from KEGG and save it as a two-column CSV with a `gene` header:

```
gene,description
APOE,apolipoprotein E
...
```

KEGG REST: `https://rest.kegg.jp/get/hsa05010` then parse the `GENE` section, or use the
KEGG pathway page `https://www.kegg.jp/pathway/hsa05010`. Place the result at
`data/hsa05010.csv` or pass its location with `--ad_pathway`.

## GWAS catalogue

The GWAS enrichment stage reads a NHGRI-EBI GWAS Catalog export restricted to
Alzheimer's disease. Download the full association table from
`https://www.ebi.ac.uk/gwas/docs/file-downloads` and filter on the disease ontology term
used in the manuscript.

## ADNI network

The ADNI co-expression network centrality file (`kTotal` per gene) is available from the
ADNI data portal under its own data-use agreement. It is not redistributed here; pass its
location with `--adni`.

## STRING

The `ppi_kegg` stage queries `https://string-db.org/api` directly and caches the returned
edge table. No interaction file is shipped with the repository.

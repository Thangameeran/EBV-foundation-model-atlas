suppressPackageStartupMessages({
  library(Seurat)
  library(patchwork)
  library(ggplot2)   # <- needed for ggtitle()
})

in_rds <- "virtual_cells_v2/sc_v2/real_sc_atlas_seurat_v2.rds"
out_dir <- "virtual_cells_v2/sc_v2"
dir.create(out_dir, recursive=TRUE, showWarnings = FALSE)

cat("Loading Seurat object...\n")
obj <- readRDS(in_rds)

p1 <- DimPlot(obj, group.by = "dataset", pt.size = 0.05) + ggtitle("Real atlas v2: by dataset")
p2 <- DimPlot(obj, group.by = "sample",  pt.size = 0.05) + ggtitle("Real atlas v2: by sample")

png(file.path(out_dir, "FigR1_UMAP_byDataset_real_v2.png"), width=2400, height=1800, res=300)
print(p1)
dev.off()

png(file.path(out_dir, "FigR2_UMAP_bySample_real_v2.png"), width=2400, height=1800, res=300)
print(p2)
dev.off()

cat("Wrote:\n  FigR1_UMAP_byDataset_real_v2.png\n  FigR2_UMAP_bySample_real_v2.png\n")

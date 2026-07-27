suppressPackageStartupMessages({
  library(Seurat)
  library(SeuratObject)
  library(Matrix)
})

in_rds   <- "virtual_cells_v2/sc_v2/real_sc_atlas_seurat_v2.rds"
viral_fn <- "virtual_cells_v2/sc_v2/universe_viral_genes_v1.txt"
outd     <- "virtual_cells_v2/sc_v2/step_v2_03"
dir.create(outd, recursive=TRUE, showWarnings=FALSE)

cat("Loading Seurat object...\n")
obj <- readRDS(in_rds)
DefaultAssay(obj) <- "RNA"

# ensure normalized layer exists
layers <- tryCatch(SeuratObject::Layers(obj[["RNA"]]), error=function(e) character(0))
if (!"data" %in% layers) {
  cat("Normalizing (data layer missing)...\n")
  obj <- NormalizeData(obj, verbose=FALSE)
}

cat("Reading viral gene list...\n")
viral <- readLines(viral_fn)
viral <- unique(trimws(viral))
viral <- viral[nzchar(viral)]

# counts + total/viral fractions
counts <- GetAssayData(obj, layer="counts")
genes_present <- intersect(viral, rownames(counts))
cat("Viral genes present:", length(genes_present), "\n")

tot <- Matrix::colSums(counts)
vir <- if (length(genes_present) > 0) Matrix::colSums(counts[genes_present, , drop=FALSE]) else rep(0, ncol(counts))
obj$viral_frac <- as.numeric(vir / pmax(tot, 1))

# lytic proxy score from normalized (log) data
data <- GetAssayData(obj, layer="data")
lp <- if (length(genes_present) > 0) Matrix::colMeans(data[genes_present, , drop=FALSE]) else rep(0, ncol(data))
obj$lytic_proxy <- as.numeric(lp)

# save updated object
out_rds <- file.path(outd, "real_sc_atlas_seurat_v2_scored.rds")
saveRDS(obj, out_rds)
cat("Wrote:", out_rds, "\n")

# figures
cat("Making figures...\n")
p_umap1 <- FeaturePlot(obj, features="viral_frac", raster=TRUE) + ggplot2::ggtitle("Real atlas v2: viral fraction")
p_umap2 <- FeaturePlot(obj, features="lytic_proxy", raster=TRUE) + ggplot2::ggtitle("Real atlas v2: lytic proxy")

ggplot2::ggsave(file.path(outd, "FigR3_UMAP_viralFrac_real_v2.png"), p_umap1, width=7.5, height=6.2, dpi=300)
ggplot2::ggsave(file.path(outd, "FigR4_UMAP_lyticProxy_real_v2.png"), p_umap2, width=7.5, height=6.2, dpi=300)

if ("dataset" %in% colnames(obj@meta.data)) {
  p_v1 <- VlnPlot(obj, features="viral_frac", group.by="dataset", raster=TRUE, pt.size=0.01) +
    ggplot2::ggtitle("Real atlas v2: viral fraction by dataset")
  p_v2 <- VlnPlot(obj, features="lytic_proxy", group.by="dataset", raster=TRUE, pt.size=0.01) +
    ggplot2::ggtitle("Real atlas v2: lytic proxy by dataset")

  ggplot2::ggsave(file.path(outd, "FigR5_Violin_viralFrac_byDataset_real_v2.png"), p_v1, width=10.5, height=5.2, dpi=300)
  ggplot2::ggsave(file.path(outd, "FigR6_Violin_lyticProxy_byDataset_real_v2.png"), p_v2, width=10.5, height=5.2, dpi=300)
} else {
  cat("NOTE: meta column 'dataset' not found; skipping violin plots.\n")
}

cat("DONE v2 Step 3.\n")
cat("Outputs folder:", outd, "\n")

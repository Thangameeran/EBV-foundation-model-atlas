x <- read.csv("GSE189141_state_axes_v2.csv")
d <- x$Host_NFKB - x$Host_MYC
cat("Host_NFKB-Host_MYC summary:\n"); print(summary(d))
cat("cor:\n"); print(cor(x$Host_NFKB, x$Host_MYC, use="complete.obs"))
cat("fraction exactly equal:\n"); print(mean(x$Host_NFKB == x$Host_MYC, na.rm=TRUE))

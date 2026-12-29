
# #######################################################
# #######################################################
# ILLUSTRATION OF CLASSIFICATION TREES WITH THE ICU DATA
# #######################################################
# #######################################################
# STAT 5474 - INTRO TO DATA MINING
# UNIVERSITY OF TEXAS AT EL PASO

setwd("C:/Users/mpokojovy/Desktop/Lab/CART")
rm(list=ls(all=TRUE))

##

# install.packages("ISLR")
# install.packages("tree")

library("ISLR")
library("tree")

dat = ISLR::Hitters
dat = na.omit(dat)

plot(density(dat$Salary))
plot(density(log(dat$Salary)))

dat$LogSalary = log(dat$Salary)

model = tree(LogSalary ~ Hits + Years, data = dat,
             control = tree.control(nobs = nrow(dat), mincut = 5))

print(model)
print(summary(model))

plot(model)
text(model, pretty = 0)

cv.model = cv.tree(model, K = 10)
plot(cv.model)

model.pruned = prune.tree(model, best = 4)
plot(model.pruned)
text(model.pruned, pretty=0)

# ====================================
# Plot of the Three Impurity Measures
# ====================================

# postscript(file="fig12-1.eps", horizontal=F, pointsize=12, bg="lightblue")
n <- 1000
misclass <- entropy <- gini <- rep(0,n)
for (i in 1:n){
    p <- i/n
    misclass[i] <- min(p, 1-p)
    entropy[i] <- - p * log(p) - (1-p)*log(1-p)
    gini[i] <- p*(1-p)
}

par(bg="lightblue", mar=rep(5,4), mfrow=c(1,1))
plot(x=(1:n)/n, y=entropy, ann=T, type="l",
    main="", xlab="p", ylab="impurity", lty=1, lwd=2, col="blue")
lines(x=(1:n)/n, y=misclass, lty=1, lwd=2, col="red")
lines(x=(1:n)/n, y=gini, lty=1, lwd=2, col="purple")
segments(0.5, -.02, .5, -2*0.5*log(0.5), lty=2)
text(x=.56, y=.27, "Gini")
text(x=.67, y=.42, "Misclass")
text(x=.79, y=.6, "Entropy")
# dev.off()



###################################################################
# DECISION TREES ILLUSTRATION, ILLUSTRATED WITH THE rpart{} PACKAGE        
####################################################################


# =======================
# BIRNG IN THE DATA
# =======================

icu <- read.table(file="icu.txt", 
    sep = "\t", header =T, na.strings = c("NA", "")); 
icu
dim(icu)
vnames <- colnames(icu); vnames
# MINOR DATA PREPARATION
icu$LOC <- ifelse(icu$LOC==0, 0, 1);
icu$STA <- factor(icu$STA, levels=c(0, 1), labels = c("Survival", "Death"))  
dat <- icu


# ==========================================================
# TH V-FOLD CROSS VALIDATION METHOD FOR TREE SIZE SELECTION
# ==========================================================

library(rpart);
# help(package="rpart")
# ?rpart

# 1, "THE rpart{} PACKAGE differs from the tree{} PACKAGE mainly in its handling 
# of surrogate variables. In most details it follows CART quite closely."
# 2, rpart{} can be used for count data and survival data
# 3, In addition, "method=" option in rpart{} can be a list of functions 
# named init, split and eval. Examples are given in the file usersplits.R
# in the sources.

# rpart() IMPLEMENTS ONLY THE 1-SE V-FOLD CROSS-VALIDATION OF CART.
# HOWEVER, IT IS EASY TO MODIFY THE PROCEDURE FOR THE TEST SAMPLE METHOD.

control0 <- rpart.control(minsplit=10, minbucket=3, maxdepth=10,
        cp=0, maxcompete=4, 
        maxsurrogate=5, usesurrogate=2, surrogatestyle=0,  		# SURROGATE SPLITS FOR MISSING DATA
        xval=10)									# SET THE VALUE V FOR V-FOLD CROSS VALIDATION
tre0 <- rpart(STA ~ . -ID, data=dat,  method="class", control=control0,
		parms=list(split="gini"))   # GINI INDEX IS THE DEFAULT. FOR ENTROPY, USE  parms=list(split="information") 
tre0; 
summary(tre0)
plot(tre0); text(tre0)

# ----------------------------------------------------------------------
# Plotting Classification Trees with the plot.rpart and rattle pckages
# ----------------------------------------------------------------------

# install.packages(c("rattle", "rpart.plot", "RColorBrewer", "party", "partykit", "caret"))
library(RColorBrewer)				# Color selection for fancy tree plot
library(party)					# Alternative decision tree algorithm
library(rJava)					# If you encounter a rJASA problem here, re-install Java.
library(partykit)					# Convert rpart object to BinaryTree
# library(caret)					# Just a data source for this script

# FUNCTION prp FROM PACKAGE rpart.plot 
library(rpart.plot)				# Enhanced tree plots
?prp
prp(tre0)						# Will plot the tree
prp(tre0,varlen=3)				# Shorten variable names if they are too long

# Interatively prune the tree
tre1 <- prp(tre0, snip=TRUE)$obj # interactively trim the tree
prp(tre1) # display the new tree

# A fancy plot from rattle
library(rattle)					# Fancy tree plot
?fancyRpartPlot
fancyRpartPlot(tre0)	


# ------------------------- 
# TREE SIZE SELECTION
# -------------------------

# APPLY 1-SE (1-STANDARD ERROR METHOD) FOR SELECT THE BEST TREE SIZE
# SUGGESTED IN THE CART METHODOLOGY.
printcp(tre0)
plotcp(tre0)      # 1-SE TREE SIZE SELECTION
# plotcp(tre0, minline = TRUE) # 1SE

cv.error <- (tre0$cptable)[,4]
a0 <- 1     # IF a0=0, THEN 0SE
SE1 <- min(cv.error) + a0*((tre0$cptable)[,5])[which.min(cv.error)]      # 1SE
position <- min((1:length(cv.error))[cv.error <= SE1])
n.size  <- (tre0$cptable)[,2] + 1  # TREE SIZE IS ONE PLUS NUMBER OF SPLITS. 
best.size <- n.size[position]; best.size
best.cp <-  sqrt(tre0$cptable[position,1] *  tre0$cptable[(position-1),1])
best.cp


# OBTAIN THE OPTIMIAL SUBTREE
# ----------------------------
best.tree <- prune(tre0, cp=best.cp)
best.tree

# TREE PLOTS  AVAILABLE IN PACKAGE rpart{}
# -----------------------------------------
par(mfrow=c(2,1), mar=c(4, 6, 4, 6))
plot(best.tree, uniform=F, branch=1, compress=T, nspace=1,
     margin=.2, minbranch=.3)
text(best.tree, splits=TRUE, FUN=text, all=F,
     pretty=NULL, digits=3, use.n=T,
     fancy=FALSE)
plot(best.tree, uniform=T, branch=.2, compress=T, 
     nspace=.4, margin=.4)
text(best.tree, splits=TRUE, FUN=text, all=F,
     pretty=0, digits=3, use.n=T,
     fancy=T, fwidth=0.5, fheight=0.5)   
# NOTE TAHT THE OPTION fancy=T DENOTES TERMINAL WITH A BOX  AND INTERNAL WITH ELLIPSOID. 

# POSTSRCIPT FILE FOR TREE PLOT, WHICH CAN BE FOUND IN YOUR WORKING DIRECTORY
post(best.tree, title=" ", filename = "besttree.eps", 
     pretty = TRUE, use.n = TRUE, horizontal = TRUE)

# OBTAINING THE PATH OR RULES THAT LEAD TO A (TERMINAL) NODE
path <- path.rpart(tre0, node=c(4, 39), pretty=0, print.it=TRUE)
names(path)
path
# LABELS
labels(best.tree)

# PREDICTION
# ?predict.rpart
pred <- predict(best.tree, newdata =dat, type="prob", 
        na.action = na.pass)   # USING THE SURROGATE SPLITS TO HANDLE MISSING VALUES
pred
names(best.tree)
best.tree$where
best.tree$splits
best.tree$frame

# ---------------------------------------------------
# OBTAIN ROC CURVE AND THE AREA UNDER THE CURVE (AUC)
# ---------------------------------------------------
# install.packages("verification") 
library(verification)
yhat <- pred[, 1]
y <- ifelse(dat$STA=="Survival", 1,0)
a.ROC <- roc.area(obs=y, pred=yhat)$A; 
AUC <- round(a.ROC, digits=4); AUC

par(mfrow=c(1,1), mar=c(4, 4, 4, 4))
mod.glm <- verify(obs=y, pred=yhat, bins = FALSE)
roc.plot(mod.glm, plot.thres = NULL, main ="ROC Curve from Logistic Regression")
text(x=0.6, y=0.3, paste("Area under ROC = ", AUC, sep="")) 







# ####################################################
# TRY OUT A DIFFERENT DATA SET - THE SPAM DATA
# ####################################################

spam <- read.table(file="http://www.stat.cmu.edu/~larry/all-of-statistics/=data/spam.dat",head=F)
names(spam) <- read.table('http://www.stats.uwaterloo.ca/~hachipma/stat946/spambase.col')[[1]]
head(spam)

# PARTITION DATA
training.id <- sort(sample(nrow(spam),3065))
spam.train <- spam[training.id,]
spam.test <- spam[-training.id,]

library(rpart)
control0 <- rpart.control(minsplit=10, minbucket=3, maxdepth=15,
        cp=0, maxcompete=4, 
        maxsurrogate=5, usesurrogate=2, surrogatestyle=0,  		# SURROGATE SPLITS FOR MISSING DATA
        xval=10)									# SET THE VALUE V FOR V-FOLD CROSS VALIDATION
tre0 <- rpart(spam~., data=spam.train, method='class', control=control0,
	parms=list(split='information'))
plot(tre0)
plotcp(tre0)
dev.print(postscript, 'spam-fig1.ps', paper='special', height=6, width=10)
printcp(tre0)

btre <- prune(tre0, cp=.0028)
plot(btre, uniform=T, compress=T, margin=.05)
text(btre, use.n=T)
dev.print(postscript, 'spam-fig2.ps', paper='special', height=8.5, width=11)

print(btre, cp=.05)

# TRAINING ERROR
btre.train.class <- predict(btre, type='class')
table(predicted=btre.train.class, actual=spam.train$spam)

# TEST ERROR
btre.test.class <- predict(btre, type='class', newdata=spam.test)
table(predicted=btre.test.class, actual=spam.test$spam)

# PREDICTED PROBABILITY FOR MAKING ROC CURVE
btre.test.p <- predict(r2, type='prob', newdata=spam.test)[,2]



################  END ######################

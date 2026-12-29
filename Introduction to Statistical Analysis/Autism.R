setwd("C:/Users/MPVC_/OneDrive/Escritorio/PhD/Stat 5428")

library(tidyverse)
library(tidyr)
library(dplyr)
library(ggplot2)


#Read file
autism = read_csv(file = ("autism.csv"),col_names=TRUE)
summary(autism)
autism$austim



#Transform variables
autism$autism <- ifelse(autism$austim=="yes", 1, 0);
autism$gender <- as.factor(autism$gender)
autism$ethnicity <- as.factor(autism$ethnicity)
autism$jundice <- as.factor (autism$jundice)
autism$contry_of_res <- as.factor(autism$contry_of_res)
autism$used_app_before <- as.factor(autism$used_app_before)
autism$age_desc <- as.factor(autism$age_desc)
autism$relation <- as.factor(autism$relation)
autism$austim <- as.factor(autism$austim)
autism$autism
autism$...1<- NULL
autism$austim<-NULL
summary(autism)
#which(is.na(autism))

###Impute na's
library(mice)
fit.mice <- mice(autism, m=5, maxit = 5, method = 'rf')
summary(fit.mice)
autism.imputed <- complete(fit.mice,1)
dim(autism.imputed)
dat <- as.data.frame(autism.imputed)
summary(dat)

dat$age_desc <- NULL
#Fitting the model
fit.full <- glm(autism~.,family = binomial, data = dat)
summary(fit.full)
names(summary(fit.full))
BIC(fit.full)

#Using only the significant variables for the model.
fit.sig <- glm(autism~gender+jundice+contry_of_res,family = binomial, data = dat)
summary(fit.sig)
names(summary(fit.full))
BIC(fit.full)

#ROC and AUC
library(verification)
library(cvAUC)
library(verification)
#fit.sig
n <- NROW(dat)
p.jk.sig <- rep(0, n)
for (i in 1:n){
  
  fit.i.sig <- glm(formula(fit.sig), data=dat[-i,], family = "binomial")
  p.jk.sig[i] <- predict(fit.i.sig, newdata=dat[i,], type="response")
}
y <- dat$autism
yhat <- p.jk.sig
AUC <- ci.cvAUC(predictions=yhat, labels=y, folds=1:n, confidence=0.95)
AUC
auc.ci = AUC$ci
mod.glm <- verify(obs=y, pred=yhat)
roc.plot(mod.glm, plot.thres = NULL)
text(x=0.2, y=0.2, paste("Area under ROC =", round(AUC$cvAUC, digits=3), 
                         "with 95% CI (", round(auc.ci[1], digits = 3), ",", round(AUC$ci, digits=3)[2], ").",
                         sep=" "), col="blue", cex=1.2)

#fit.full
n <- NROW(dat)
p.jk.full <- rep(0, n)
for (i in 1:n){
  
  fit.i.full <- glm(formula(fit.full), data=dat[-i,], family = "binomial")
  p.jk.full[i] <- predict(fit.i.full, newdata=dat[i,], type="response")
}
y <- dat$liver
yhat.full <- p.jk.full
AUC.full <- ci.cvAUC(predictions=yhat.full, labels=y, folds=1:n, confidence=0.95)
AUC.full
auc.ci = AUC.full$ci
mod.glm <- verify(obs=y, pred=yhat.full)
roc.plot(mod.glm, plot.thres = NULL)
text(x=0.2, y=0.2, paste("Area under ROC =", round(AUC.full$cvAUC, digits=3), 
                         "with 95% CI (", round(auc.ci[1], digits = 3), ",", round(AUC.full$ci, digits=3)[2], ").",
                         sep=" "), col="blue", cex=1.2)


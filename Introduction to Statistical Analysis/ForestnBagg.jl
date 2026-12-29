

## This example is taken from https://www.machinelearningplus.com/julia/logistic-regression-in-julia-practical-guide-with-examples/

using CSV, Plots,GLM, DataFrames

using RCall
@rlibrary rpart
#@rlibrary partykit
@rlibrary ggplot2
@rlibrary rattle

# For dataset: https://raw.githubusercontent.com/selva86/datasets/master/Churn_Modelling.csv

df=DataFrame(CSV.File("C:\\Users\\MPVC_\\OneDrive\\Escritorio\\PhD\\Stat 5428\\Churn_Modelling.csv"))
describe(df)


# model
select!(df, Not([:RowNumber, :CustomerId,:Surname]))
first(df,5)

# train and test dataset

n, p=size(df)

using Random, Statistics, StatsBase
Random.seed!(23123)

#ind=randperm(n)

ind=randperm(n)
df1= df[1:6000,:]
df2=df[6001:10000,:]


#df1= df[sample(1:10000,6000),:]

#ind1=randperm(n)
#df2=df[sample(1:10000,6000),:]
# Model fitting on Train dataset
fm = @formula(Exited ~ CreditScore + Age + Tenure + Balance + NumOfProducts + HasCrCard + IsActiveMember + EstimatedSalary + Geography+Gender)

logit1 = GLM.glm(fm, df1, Binomial(), LogitLink())
logit2 = GLM.glm(fm, df2, Binomial(), LogitLink())


treemodel=rpart(fm,df1)
fancyRpartPlot(treemodel)

treemodel2=rpart(fm,df2)
fancyRpartPlot(treemodel2)


#
plotcp(treemodel)
plotcp(treemodel2)



#
printcp(treemodel)
printcp(treemodel2)


#######################################
###### Random forest & Bagging
#######################################
@rlibrary(randomForest)

#for i in 1:ntree 
#  for j in 1:nvar
rfmodel=randomForest(fm , data = df1,mtry=10)
#predict(rfmodel,df2)
#rfmodel


R"plot($rfmodel)"

varImpPlot(rfmodel)

# Bagging
bagmodel=randomForest(fm , data = df1,mtry=10)
bagmodel

Xdf=df1[:,1:10]
Ydf=df1[:,11]

trf=tuneRF(Xdf,Ydf,2,300,1, improve=0.01)

bagp= R"predict($rfmodel,$df2)"
myrfcv=rfcv(Xdf,Ydf)
myrfcv["n.var"]

#Random Fores with 4
rfmodel=randomForest(fm , data = df1,mtry=4)
rfp=R"predict($rfmodel,$df2)"
rfmodel

R"plot($rfmodel)"
varImpPlot(rfmodel)

################################################
### Boosting ############################
##########################################
@rlibrary gbm
using CategoricalArrays

df.Geography=CategoricalArray(df.Geography)
levels(df.Geography)

#recode(df.Geography,"France" => 1, "Germany" => 2, "Spain" => 3)

df.Gender=CategoricalArray(df.Gender)

using Random, Statistics, StatsBase
Random.seed!(23123)

#ind=randperm(n)
df1= df[sample(1:10000,6000),:]

#ind1=randperm(n)
df2=df[sample(1:10000,6000),:]


gbmfit=gbm(fm,distribution="bernoulli",data=df1,var"n.trees"=1000,var"cv.folds"=3)

names(gbmfit)

minimum(gbmfit[Symbol("cv.error")])

sqrt(minimum(gbmfit[Symbol("cv.error")]))
#
#for cross validation gbm_perf(gbmfit, var"oobag.curve"= false, method = "cv")
gbm_perf(gbmfit,var"oobag.curve" = true,method="OOB")

# tuning more parameters
# creating hyperparameter grid

@rimport base as rbase

hyper_grid = rbase.expand_grid(shrinkage = [.01, .1, .3],  interaction_depth = [1, 3, 5],
  minobsinnode = [5, 10, 15],
  bag_fraction = [.65, .8, 1], 
  optimal_trees = 0.0,               # a place to dump results
  min_RMSE = 0.0                     # a place to dump results
)

rbase.dim(hyper_grid)

Threads.@threads for i in 1:rbase.dim(hyper_grid)[1]
    gbm_tune=gbm(fm,distribution="bernoulli",data=df,var"n.trees"=1000,
                    var"interaction.depth"=hyper_grid[:interaction_depth][i],
                    shrinkage=hyper_grid[:shrinkage][i],
                    var"n.minobsinnode"=hyper_grid[:minobsinnode][i],
                    var"bag.fraction"=hyper_grid[:bag_fraction][i],
                    var"train.fraction"=0.6)

        hyper_grid[:optimal_trees][i]= rbase.which_min(gbm_tune[Symbol("valid.error")])

        hyper_grid[:min_RMSE][i]= sqrt(minimum(gbm_tune[Symbol("valid.error")]))
        println(i)
end

## 
minindex=rbase.which_min(hyper_grid[:min_RMSE])

i=convert(Int,minindex)

gbmfitfinal= gbm(fm,distribution="bernoulli",data=df,var"n.trees"=1000,
var"interaction.depth"=hyper_grid[:interaction_depth][i],
shrinkage=hyper_grid[:shrinkage][i],
var"n.minobsinnode"=hyper_grid[:minobsinnode][i],
var"bag.fraction"=hyper_grid[:bag_fraction][i],
var"train.fraction"=0.6)


## variable importance

summary_gbm(gbmfitfinal,cBars=10,method=relative_influence,las=2)


Base.names(gbmfitfinal)

#pretty_gbm_tree(gbmfitfinal,var"i.tree"=24)

plot_gbm(gbmfitfinal,var"i.var"=8, type="response")


testpred=predict_gbm(gbmfitfinal,df2,type="response")


#calibrate_plot(df2[!,:Exited], testpred)

































#########################
################################
ptreemodel=prune(treemodel,cp=0.013)
fancyRpartPlot(ptreemodel)

@rput ptreemodel testdf

R"treetestpred=predict(ptreemodel,testdf)"
#@rget treetestpred
# 


#deviance(logit)
#
tpred=GLM.predict(logit, testdf)

# confusion matrix
tpredbin=ifelse.(tpred .>= 0.5 , 1 , 0)

#using RCall

R"library(ROCR)"

target=testdf.Exited
@rput tpred
@rput target

### use tpred for logistic
### use treetestpred for tree below

R"pred=prediction(treetestpred,target)"
R"pred2=prediction(tpred,target)"

R"""perf=performance(pred,"tpr","fpr")"""
R"""perf2=performance(pred2,"tpr","fpr")"""


## Tree model ROC versus Logistic ROC

R"plot(perf,colorize=TRUE)"
R"plot(perf2, add=TRUE, colorize=FALSE)"



### AUC values  Tree model is better
R""" aucout=performance(pred, measure = "auc")"""
R"auc = aucout@y.values[[1]]"

R""" aucout2=performance(pred2, measure = "auc")"""
R"auc2 = aucout2@y.values[[1]]"



@rget auc


###################################################
######## Instability of Trees ####################






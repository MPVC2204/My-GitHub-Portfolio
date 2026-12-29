

## This example is taken from https://www.machinelearningplus.com/julia/logistic-regression-in-julia-practical-guide-with-examples/

using CSV, Plots,GLM, DataFrames


# For dataset: https://raw.githubusercontent.com/selva86/datasets/master/Churn_Modelling.csv

df=DataFrame(CSV.File("C:\\Users\\MPVC_\\OneDrive\\Escritorio\\PhD\\Stat 5428\\Churn_Modelling.csv"))
describe(df)

names(df)
first(df,3) 
# unbalanced : need to fix this for prediction later
sum(df.Exited), length(df.Exited)-sum(df.Exited)

# model
select!(df, Not([:RowNumber, :CustomerId,:Surname]))
first(df,5) |> pretty

# train and test dataset

n, p=size(df)

using Random, Statistics
Random.seed!(23123)

ind=randperm(n)
traindf= df[1:6000,:]
testdf=df[6001:10000,:]

# Model fitting on Train dataset
fm = @formula(Exited ~ CreditScore + Age + Tenure + Balance + NumOfProducts + HasCrCard + IsActiveMember + EstimatedSalary + Geography)

logit = glm(fm, traindf, Binomial(), LogitLink())

# 
deviance(logit)
#
tpred=predict(logit, testdf)
R"class(tpred)"
# confusion matrix
tpredbin=ifelse.(tpred .>= 0.5 , 1 , 0)

using RCall

R"library(ROCR)"

target=testdf.Exited
@rput tpred
@rput target

R"pred=prediction(tpred,target)"
R"""perf=performance(pred,"tpr","fpr")"""
R"plot(perf,colorize=TRUE)"

R""" aucout=performance(pred, measure = "auc")"""
R"auc = aucout@y.values[[1]]"

@rget auc

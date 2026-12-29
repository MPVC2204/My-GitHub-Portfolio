
using RDatasets, DataFrames ,Random, StatsBase
Random.seed!(20210909)



iris= RDatasets.dataset("datasets", "iris")

#iris=dataset("datasets", "iris")


# H0: mu=5.9 vs Ha: mu !=0 (t-test)
x=iris[!,:SepalLength]


# 
using HypothesisTests
OneSampleTTest(x, 5.9)

rand(100)
#
# null hypothesis H0: mu=5.9
# alternatives  Ha: mu != 5.9
# using bootstrap procedure
using Statistics

xbar=mean(x)
atobs=xbar/(std(x)/sqrt(150))

n=length(x)
B= 1000
Bmean=zeros(B)
tobs=zeros(B)
xnew=x .- mean(x) .+5.9
# Bootstrap to find the sampling distribution
for i in 1:B
    bdata=sample(xnew,n; replace=true, ordered=false)
Bmean[i]=mean(bdata)
tobs[i]=mean(bdata)/(std(bdata)/sqrt(150))
end

mean(Bmean)
# confidence interval
cp=percentile(Bmean, [2.5,97.5])
# p-value
mean(Bmean .>= xbar)

mean(tobs .>= atobs)

using Gadfly
plot(x=Bmean,Geom.histogram)
plot(x=tobs,Geom.histogram)

#
using GLM
#Regression model
model=@formula(SepalLength~PetalLength)

myreg=lm(model, iris)
%How much does my variable explains
r2(myreg)

%Using OneWayANOVATest
using ANOVA
Anova(myreg)


# plots
Gadfly.plot(iris,x=:PetalLength,y=:SepalLength,Geom.point)
Gadfly.plot(iris,x=:PetalLength,y=:SepalLength,Geom.point, intercept=[4.3066],slope=[0.4089],Geom.abline( color="red"))

#
coef(myreg)
stderror(myreg)
residuals=iris.SepalLength-fitted(myreg)
Gadfly.plot(iris, y=residuals,Geom.boxplot)

##############Call R software in Julia#################

using RCall
R"12+35"
x=iris.SepalLength
R"mean($x)"
@rput x
@rget x2
###################Linear regresion in R####################
R"lm($model,$iris)"
R"summary(lm($model,$iris))"

###########################
@rimport base as rbase
rbase.summary(x)

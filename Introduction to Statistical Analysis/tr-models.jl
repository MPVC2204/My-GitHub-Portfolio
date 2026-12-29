
using BoxCoxTrans, Distributions, UnicodePlots

#
x = rand(Gamma(2,2), 10000) .+ 1;
#histogram(rand(Gamma(2,2),10000))

histogram(x)

BoxCoxTrans.transform(x)
BoxCoxTrans.lambda(x)

histogram(BoxCoxTrans.transform(x))
boxplot(x)

# optimal transformed 
BoxCoxTrans.lambda(x).value

# for lambda=0
histogram(BoxCoxTrans.transform(x, 0.0))
#When lambda is close to zero use lambda 0 which is the log transformation
#When lambda is close to 0.5 use the sqrt transformation.
boxplot(BoxCoxTrans.transform(x))
########################################
## Multiple Regression models
###########################################
using RDatasets,DelimitedFiles, DataFrames
#LifeCycleSavings = dataset("datasets", "LifeCycleSavings")

# exploratory
abalone=DataFrame(readdlm("C:\\Users\\MPVC_\\OneDrive\\Escritorio\\PhD\\Stat 5428\\abalone.data",','),:auto)
describe(abalone)

cnames=["Sex", "Length", "Diameter",	"Height",	"Wholeweight",	"Shuckedweight",	"Visceraweight", "Shellweight", "Rings"]
rename!(abalone,Symbol.(cnames))

describe(abalone)

abalone[!,:Age] = abalone.Rings .+ 1.5 

# histogram for the dependent variable
histogram(abalone.Age)


abalone.Length=convert.(Float64, abalone.Length)
abalone.Diameter=convert.(Float64, abalone.Diameter)
abalone.Height=convert.(Float64, abalone.Height)
abalone.Wholeweight=convert.(Float64, abalone.Wholeweight)
abalone.Shuckedweight=convert.(Float64, abalone.Shuckedweight)

abalone.Visceraweight=convert.(Float64, abalone.Visceraweight)
abalone.Shellweight=convert.(Float64, abalone.Shellweight)
abalone.Age=convert.(Float64, abalone.Age)

describe(abalone)





## multiple regression model
using GLM
f1=@formula(Age~Sex+Length+Diameter+Height+Wholeweight+Shuckedweight+Visceraweight+Shellweight)

m1=lm(f1, abalone)
r2(m1)
# histogram of residuals
histogram(residuals(m1))
scatterplot(predict(m1),residuals(m1))
## BoxCoxTrans
abalone[!,:bage]=BoxCoxTrans.transform(abalone.Age)
histogram(abalone.bage)

f2=@formula(bage~Sex+Length+Diameter+Height+Wholeweight+Shuckedweight+Visceraweight+Shellweight)

m2=lm(f2, abalone)

using RegressionTables
#
regtable(m1,m2)

#
histogram(residuals(m2))

scatterplot(predict(m2),residuals(m2))

## value of optimal transf
BoxCoxTrans.lambda(abalone.Age)
r2(m2)
#######################################
## Alternating Conditional Expectation
######################################
# we use R package acepack
using RCall
## better to install packages in R
#R"""install.packages("acepack")"""
R"library(acepack)"

@rput abalone

## First method
x=Matrix(abalone[:,2:8])
y=abalone[:,10]

R"amod1=ace($x,$y)"

## second method
R"x=abalone[,2:8]"
R"y=unlist(abalone[,10])"

R"amod=ace(x,y)"
## plots
# view the response transformation
R"plot(amod$y, amod$ty)"
# view x transformation
R"plot(amod$x[1,], amod$tx[,1])"
# linearity
R"plot(amod$tx[,1],amod$ty)"

## exporting to julia
@rget amod

#
scatterplot(amod[:y],amod[:ty])

# PLEASE DO THE REMAINING PLOTS
scatterplot(amod[:x][3,:],amod[:tx][:,3])

############################################
## Linear Probability Models & Generalized linear models
#############################################


abalone[!,:binAge]=  ifelse.(abalone.Age .>= mean(abalone.Age), 1, 0)



using GLM

f3=@formula(binAge~Sex+Length+Diameter+Height+Wholeweight+Shuckedweight+Visceraweight+Shellweight)

# changing the reference category
m3=lm(f3,abalone, contrasts=Dict(:Sex => DummyCoding(base="I")))

# checking assumptions
r3=residuals(m3)
p3=predict(m3)

# linearity
scatterplot(abalone[!,:Length],abalone[!,:binAge])
# normality
histogram(r3)
# independence
lineplot( r3)
# heteroscedasticity
scatterplot(p3,r3)

# fixing heteroscedasticity
var3=p3 .* (1 .- p3)
w= sqrt.(abs.(var3))

### Weighted least squares
##  (For you)
## COmputing the Omega matrix
using LinearAlgebra
omega=Diagonal(r3.^2)
C=sqrt(omega)
Cinv=inv(C)
weights=diag(Cinv)
# transformed dataset
#ystar=vec(Cinv*abalone[:,2])
#Xstar=Cinv*hcat(ones(50),abalone[!,:Speed])
model2a=fit(LinearModel,Xstar,ystar)



########################logistic regression
m4=glm(f3, abalone,Binomial(), LogitLink(),contrasts=Dict(:Sex => DummyCoding(base="I")))

p4=predict(m4)
histogram(p4)






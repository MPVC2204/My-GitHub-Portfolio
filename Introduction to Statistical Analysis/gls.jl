using DataFrames, RDatasets, GLM, RegressionTables

cars=dataset("datasets","cars")

model1=lm(@formula(Dist~Speed),cars)

# compute predicted and residuals
pred1=predict(model1)
residuals(model1)
res1=cars[!,:Dist]-pred1

# diagnostic plots
#using Gadfly

cars[!,:pred]=pred1

#using Pkg
#Pkg.add("Plots")
using Plots
#
# residuals vs fitted
Plots.plot(pred1,res1,seriestype=:scatter)

### scatter plot with overlaying the fit

Plots.plot(cars[!,:Speed],pred1,seriestype=:scatter,legend=:bottomright,label="Predicted")
Plots.plot!(cars[!,:Speed],cars[!,:Dist],seriestype=:scatter,legend=:bottomright,label="Actual")


# index plot
Plots.plot(res1)



## COmputing the Omega matrix
using LinearAlgebra
omega=Diagonal(res1.^2)
C=sqrt(omega)
Cinv=inv(C)
weights=diag(Cinv)
# transformed dataset
ystar=vec(Cinv*cars[:,2])
Xstar=Cinv*hcat(ones(50),cars[!,:Speed])


## one way of doing weighted least squares
model2= lm(@formula(Dist~Speed),cars,wts=weights)
#model2=glm(@formula(Dist ~ Speed),cars, Normal(), IdentityLink(), wts=weights)

## alternative formulation for weighted least squares
model2a=fit(LinearModel,Xstar,ystar)
#
pred2=predict(model2)
res2=residuals(model2)

# plots looks weird
Plots.plot(pred2,res2,seriestype=:scatter)

Plots.plot!(pred1,res1,seriestype=:scatter,color=:red)

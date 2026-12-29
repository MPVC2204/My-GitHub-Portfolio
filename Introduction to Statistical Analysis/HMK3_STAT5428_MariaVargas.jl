# Reading pkgs
using CSV
using RDatasets
using DataFrames
using Statistics
using StatsBase
using Random
using Pkg
Random.seed!(20210909)

## reading data from CSV file
diabetes= CSV.read("C:\\Users\\MPVC_\\OneDrive\\Escritorio\\PhD\\Stat 5428\\diabetes.csv",DataFrame)
describe(diabetes)


###1.For the variable “Pregnancies”, can we conclude that the mean of the population
###from which the sample was drawn is greater than 8?

# H0: mu>8 vs Ha: mu <= 8(t-test)
x_p=diabetes[!,:Pregnancies]
using HypothesisTests
OneSampleTTest(x_p, 8)

### We reject Ho the mean of the population from which the sample was drawn for the variable "Pregnancies"is not greater than 8.

###2. By repeatedly drawing multiple random samples from the variable “Pregnancy”,
###please plot the sampling distribution (histogram and boxplots) of the proposed
###test statistic in part 1.
Random.seed!(20210909)
rand(100)
#
# null hypothesis H0: mu>8
# alternatives  Ha: mu <= 8
# using bootstrap procedure
using Statistics

xbar_p=mean(x_p)
atobs_p=xbar_p/(std(x_p)/sqrt(768))

n=length(x_p)
B= 1000
Bmean_p=zeros(B)
tobs_p=zeros(B)
xnew_p=x_p .- mean(x_p) .+8
# Bootstrap to find the sampling distribution
for i in 1:B
    bdata=sample(xnew_p,n; replace=true, ordered=false)
Bmean_p[i]=mean(bdata)
tobs_p[i]=mean(bdata)/(std(bdata)/sqrt(768))
end

mean(Bmean_p)
# confidence interval
cp=percentile(Bmean_p, [5,95])
# p-value
mean(Bmean_p .>= xbar_p)

mean(tobs_p .>= atobs_p)

using Gadfly
plot(x=Bmean_p,Geom.histogram)
plot(x=tobs_p,Geom.histogram)
plot(y=Bmean_p,Guide.ylabel("Boost strap mean"), Guide.xlabel("Pregnancy"),Geom.boxplot)
plot(y=tobs_p,Guide.ylabel("Tobserved"),Guide.xlabel("Pregnancy"),Geom.boxplot)
###After drawning multiple random samples.  And taking the mean for the pregnancy variable.  The mean value is equal to 8.

###3. For the variable “Outcome”, can we claim that the proportion of diabetes women
###in the population is different from 0.5.
# H0: mu=0.5 vs Ha: mu != 0.5(t-test)
x_o=diabetes[!,:Outcome]
using HypothesisTests
OneSampleTTest(x_o, 0.5)

### According to the p-value, we can reject Ho.  Mean different than 0.5 for the outcome variable.

###4. Repeat step 2 for the variable and the test statistic used in part 3.

Random.seed!(20210909)
rand(100)
# null hypothesis H0: m=0.5
# alternatives  Ha: mu != 0.5
# using bootstrap procedure
using Statistics

xbar_o=mean(x_o)
atobs_o=xbar_o/(std(x_o)/sqrt(768))

n=length(x_o)
B= 1000
Bmean_o=zeros(B)
tobs_o=zeros(B)
xnew_o=x_o .- mean(x_o) .+0.5
# Bootstrap to find the sampling distribution
for i in 1:B
    bdata=sample(xnew_o,n; replace=true, ordered=false)
Bmean_o[i]=mean(bdata)
tobs_o[i]=mean(bdata)/(std(bdata)/sqrt(768))
end

mean(Bmean_o)
# confidence interval
cp=percentile(Bmean_o, [2.5,97.5])
# p-value
mean(Bmean_o .>= xbar_o)

mean(tobs_o .>= atobs_o)

using Gadfly
plot(x=Bmean_o,Geom.histogram)
plot(x=tobs_o,Geom.histogram)
plot(y=Bmean_o,Guide.ylabel("Boost strap mean"), Guide.xlabel("Outcome"),Geom.boxplot)
plot(y=tobs_o,Guide.ylabel("Tobserved"),Guide.xlabel("Outcome"),Geom.boxplot)


###5. From this sample data, can we claim that the mean number of pregnancies for
###the women in group 1 (Outcome=1) is different from the mean number of
###pregnancies in group 2 (Outcome=0), in the population.

Gadfly.plot(diabetes,xgroup=:Outcome, y=:Pregnancies, Geom.subplot_grid(Geom.boxplot))
# H0: mu_1=mu_0 vs Ha: mu_1!=mu-0(t-test)
gdf=groupby(diabetes,:Outcome)
x_0=select(gdf,:Pregnancies)
x_0=groupby(x_0,:Outcome)
x_1=x_0[1]
x_1_mean=mean(x_1[!,:Pregnancies])
x_2=x_0[2]
x_2_mean=mean(x_2[!,:Pregnancies])

using HypothesisTests
UnequalVarianceTTest(x_1[:,2], x_2[:,2])

### According to the results of the ttest at a confidence level of 95% we reject Ho. There is a difference in the mean of Pregancies with different outcomes.
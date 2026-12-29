# Required libraries
using CSV, RDatasets, DataFrames, Statistics, StatsBase

## For your homework: reading data from CSV file
#diabetes= CSV.read("diabetes.csv", DataFrame)
#describe(diabetes)

# List of datasets available in the package RDatasets
#RDatasets.datasets()

# Loading the iris data
myiris= RDatasets.dataset("datasets", "iris")
# description of the data
describe(myiris)

##  Descriptive Statistics
# mean
#myiris.SepalWidth
mean(myiris[:,1])
mean(myiris.SepalLength)
mean(myiris[!,:SepalLength])

mean(myiris.SepalWidth)
# variance
var(myiris[:,1])
var(myiris.SepalLength)
var(myiris[!,:SepalLength])

# standard deviation
std(myiris[:,1])
std(myiris.SepalLength)
std(myiris[!,:SepalLength])

##################################################
##################################################
nnames=names(myiris)

for vname in nnames[1:4]
println(vname,":" , mean_and_var(myiris[!,Symbol(vname)]))
end

##########################
# : mean and var/standard deviation
mean_and_var(myiris[:,1])
mean_and_var(myiris.SepalLength)
mean_and_var(myiris[!,:SepalLength])

mean_and_std(myiris[:,1])
mean_and_std(myiris.SepalLength)
mean_and_std(myiris[!,:SepalLength])

# Skewness & kurtosis
skewness(myiris[!,:SepalLength])
kurtosis(myiris[!,:SepalLength])

# median & mode
median(myiris.SepalLength)
mode(myiris.SepalLength)

#
[mean_and_var(myiris.SepalLength)  mean_and_std(myiris.SepalLength)]

# quantiles & percentiles
quantile(myiris.SepalLength, [0.5, 0.25, 0.5, 0.75, 0.95])
percentile(myiris.SepalLength,(0:5:100))
# To see what does it mean (0:10:100)
collect(0:10:100)

# coeff. of variation
variation(myiris.SepalLength)
std(myiris.SepalLength)/mean(myiris.SepalLength)

######################################################
#################################################
## Plots
#################################################
## with Gadfly package

using Gadfly

Gadfly.plot(myiris, x=:Species, Stat.histogram, Geom.bar)

Gadfly.plot(myiris, x=:SepalLength, Stat.histogram(bincount=5, density=true))

Gadfly.plot(myiris, x=:SepalLength, color=:Species, Geom.histogram(bincount=10))

p1=Gadfly.plot(myiris, xgroup=:Species, x=:SepalLength, color=:Species, Geom.subplot_grid(Geom.histogram(bincount=10)))

p2=Gadfly.plot(myiris, xgroup=:Species, y=:SepalLength, color=:Species, Geom.subplot_grid(Geom.boxplot))

# for horizontally stacking both p1 and p2 plots
hstack(p1,p2)

# for vertically stacking both p1 and p2 plots
vstack(p1,p2)


# line plot
Gadfly.plot(myiris, y=:SepalLength, color=:Species, Geom.line)

# scatterplot

p11=Gadfly.plot(myiris, x=:SepalWidth, y=:SepalLength,  Geom.point)


p12=Gadfly.plot(myiris, x=:SepalWidth, y=:SepalLength, color=:Species, Geom.point)

using Plots
png(p12,"scatter")

vstack(p11,p12)

# line plot
Gadfly.plot(myiris, x=:SepalWidth, y=:SepalLength, color=:Species, Geom.line)

Gadfly.plot(myiris, x=:SepalWidth, y=:SepalLength, color=:Species, Geom.path)

# save plots
#using Pkg
Pkg.add("Cairo")
using Cairo
draw(PDF("test.pdf", 4inch,3inch), p12)


#######################################
## with PlotlyJS package

using PlotlyJS

p = PlotlyJS.plot(rand(10, 4))


# barplot
uc= unique(myiris.Species)
y=[sum(myiris.Species .== uc[i]) for i in 1:3]
df=DataFrame(uc=uc,y=y)
PlotlyJS.plot(df,x=:uc,y=:y,kind="bar")

# histogram
plot(histogram(myiris,x=:SepalLength, color=:Species, name="Sepal Length"),
Layout(yaxis_title="Frequency",xaxis_title="SepalLength"))

#
plot(myiris, x=:SepalLength, kind="histogram", color=:Species, Layout(barmode="stack"))

#

# boxplot
plot(box(myiris,x=:SepalLength,name="Sepal Length"),
Layout(yaxis_title="Frequency",xaxis_title="SepalLength"))



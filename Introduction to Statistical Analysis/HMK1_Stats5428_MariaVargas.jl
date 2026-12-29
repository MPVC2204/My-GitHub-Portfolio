# Reading pkgs
using CSV
using RDatasets
using DataFrames
using Statistics
using StatsBase

## reading data from CSV file
diabetes= CSV.read("C:\\Users\\MPVC_\\OneDrive\\Escritorio\\PhD\\Stat 5428\\diabetes.csv",DataFrame)
describe(diabetes)


# 1.Calculate the mean, median, standard deviation, IQR, skewness, and kurtosis for all the variables
nnames = names(diabetes)
for vname in nnames[1:9]
    println(vname,"mean and standard deviation:" , mean_and_std(diabetes[!,Symbol(vname)]))
    println(vname,"median:" , median(diabetes[!,Symbol(vname)]))
    println(vname,"quantiles:" , quantile(diabetes[!,Symbol(vname)], [0.5, 0.25, 0.5, 0.75, 0.95]))
    println(vname,"skewness:" , skewness(diabetes[!,Symbol(vname)]))
    println(vname,"kurtosis:" , kurtosis(diabetes[!,Symbol(vname)]))
end

#2. For each variable, construct a histogram with 5 bins and comment on the shape of the distribution. 
#Identify the variables that have similar histograms in terms of the shape. 
#Repeat this process with 10 bins and 20 bins. What do you observe?

#Histogram
using Gadfly

# 5 bins histograms
Gadfly.plot(diabetes, x=:BMI, Geom.histogram(bincount=5, density=true))
Gadfly.plot(diabetes, x=:Pregnancies, Geom.histogram(bincount=5, density=true))
Gadfly.plot(diabetes, x="SkinThickness", Geom.histogram(bincount=5, density=true))
Gadfly.plot(diabetes, x="Glucose", Geom.histogram(bincount=5, density=true))
Gadfly.plot(diabetes, x="BloodPressure", Geom.histogram(bincount=5, density=true))
Gadfly.plot(diabetes, x="Insulin", Geom.histogram(bincount=5, density=true))
Gadfly.plot(diabetes, x="DiabetesPedigreeFunction", Geom.histogram(bincount=5, density=true))
Gadfly.plot(diabetes, x="Age", Geom.histogram(bincount=5, density=true))
Gadfly.plot(diabetes, x="Outcome", Geom.histogram(bincount=5, density=true))

# The distribution of BMI with 5 bins looks almost symmetric.  
# SkinThickness is similar to number of pregnancies and insulin in the sense that both have many zero values and are skewed to the right.
#The histogram of skin thickness shows that the majority of the values are in the first two bins.
# Glucose histogram shows that the majority of the values are within the last three bins.
# The Blood Pressure histogram shows a big peak in the middle and a small tail.
# The DiabetesPedigreeFunction is skewed to the right just like the skin thickness, pregnancies and insulin histograms.
# Most of the values are within the first two bins that go from 20 years to 45 aproximately.
#Outcome is a binary variable so it only has values of 0 and 1.




# 10 bins hitograms
Gadfly.plot(diabetes, x="BMI",Geom.histogram(bincount=10, density=true))
Gadfly.plot(diabetes, x="Pregnancies", Geom.histogram(bincount=10, density=true))
Gadfly.plot(diabetes, x="SkinThickness", Geom.histogram(bincount=10, density=true))
Gadfly.plot(diabetes, x="Glucose", Geom.histogram(bincount=10, density=true))
Gadfly.plot(diabetes, x="BloodPressure", Geom.histogram(bincount=10, density=true))
Gadfly.plot(diabetes, x="Insulin", Geom.histogram(bincount=10, density=true))
Gadfly.plot(diabetes, x="DiabetesPedigreeFunction", Geom.histogram(bincount=10, density=true))
Gadfly.plot(diabetes, x="Age", Geom.histogram(bincount=10, density=true))
Gadfly.plot(diabetes, x="Outcome", Geom.histogram(bincount=10, density=true))

#With the ten bins we can observe a gap o values in the BMI, skin thickness and glucose histograms not appreciated in the 5 bin histograms.
#The skin thickness histogram with 10 bins let us know that the majority of the values are in a more restricted domain, from 0 to 15.
# The glucose histogram with 10 bins shows that the majority of the values are from 100 to 125.

# 20 bins histogramsGadfly.plot(diabetes, x="BMI",Geom.histogram(bincount=20, density=true))
Gadfly.plot(diabetes, x="Pregnancies", Geom.histogram(bincount=20, density=true))
Gadfly.plot(diabetes, x="SkinThickness", Geom.histogram(bincount=20, density=true))
Gadfly.plot(diabetes, x="Glucose", Geom.histogram(bincount=20, density=true))
Gadfly.plot(diabetes, x="BloodPressure", Geom.histogram(bincount=20, density=true))
Gadfly.plot(diabetes, x="Insulin", Geom.histogram(bincount=20, density=true))
Gadfly.plot(diabetes, x="DiabetesPedigreeFunction", Geom.histogram(bincount=20, density=true))
Gadfly.plot(diabetes, x="Age", Geom.histogram(bincount=20, density=true))
Gadfly.plot(diabetes, x="Outcome", Geom.histogram(bincount=20, density=true))

# With 20 bins the histogram of pregnancies shows that the majority of the values are between 1 and 2 pregnancies.
# For the skin thickness plots the 20 bin histogram really makes a difference because there is a huge jump between 0 and 2.5 values and 2.5 to 5 values and the rest of the distribution looks reather symmetric exept for the outlier to the right hand side.
# With 20 bins we get better understanding of the distributions.

#3. Box-and-whisker plots for all variables.



#4.Construct side-by-side boxplots for all the variables for the Outcome=1 and Outcome=0 groups. 
#Identify the variables that have boxplots with different shapes between the two groups? 
#What does it mean

Gadfly.plot(diabetes, xgroup="Outcome", y="BMI", color="Outcome", Geom.subplot_grid(Geom.boxplot))

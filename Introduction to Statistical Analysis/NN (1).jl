

###  https://www.learnbymarketing.com/tutorials/neural-networks-in-r-tutorial/

##
using CSV, DataFrames, RCall
#
bank= CSV.File("C:\\Users\\MPVC_\\OneDrive\\Escritorio\\PhD\\Stat 5428\\bank.csv") |> DataFrame

describe(bank)

using CategoricalArrays, StatsModels

## converting strings to categorical variables
bank.job=CategoricalArray(bank.job)

bank.marital=CategoricalArray(bank.marital)

bank.education=CategoricalArray(bank.education)

bank.default=CategoricalArray(bank.default)
bank.housing=CategoricalArray(bank.housing)

bank.loan=CategoricalArray(bank.loan)

bank.contact=CategoricalArray(bank.contact)

bank.month=CategoricalArray(bank.month)

bank.poutcome=CategoricalArray(bank.poutcome)
bank.y=CategoricalArray(bank.y)



## coding categories into dummies

mf = ModelFrame(@formula(age ~ 1 + job+marital+education+default+housing+loan+contact+month+poutcome+y), bank, contrasts = Dict(:x => DummyCoding(base="unemployed"), :x=>DummyCoding(base="single"), :x=>DummyCoding(base="primary"),:x=>DummyCoding(base="no"), :x=>DummyCoding(base="no"), :x=>DummyCoding(base="no"),  :x=>DummyCoding(base="unknown"), :x=>DummyCoding(base="jan"), :x=>DummyCoding(base="unknown"), :x=>DummyCoding(base="no")))


# matrix of dummies
mm=ModelMatrix(mf).m
    

mnames=coefnames(mf)

mfdf=DataFrame(mm,Symbol.(mnames))

# to print all the elements
println(mnames)

# changing the variable names to suitable
newnames=["Intc", "jobbluecollar", "jobentrepreneur", "jobhousemaid", "jobmanagement", "jobretired", "jobselfemployed", "jobservices", "jobstudent", "jobtechnician", "jobunemployed", "jobunknown", "married", "single", "educationsecondary", "educationtertiary", "educationunknown", "defaultyes", "housingyes", "loanyes", "contacttelephone", "contactunknown", "aug", "dec", "feb", "jan", "jul", "jun", "mar", "may", "nov", "oct", "sep", 
"poutcomeother", "poutcomesuccess", "poutcomeunknown", "yyes"]

rename!(mfdf,newnames)
describe(mfdf)

### Standardization by min and max for continuous variables
#Min Max Normalization
mfdf.sbalance= (bank.balance .- minimum(bank.balance)) ./
                  (maximum(bank.balance) - minimum(bank.balance))
mfdf.sage = (bank.age .- minimum(bank.age)) ./ (maximum(bank.age) .- minimum(bank.age))
mfdf.sprevious = (bank.previous .- minimum(bank.previous)) ./
                  (maximum(bank.previous) .- minimum(bank.previous))
mfdf.scampaign = (bank.campaign .- minimum(bank.campaign)) ./
                  (maximum(bank.campaign) .- minimum(bank.campaign))


describe(mfdf)

# to get the right hand side formula
join(names(mfdf),"+")

## Consider a sample of size 1000 for training data
using Random, StatsBase

Random.seed!(1234)

mfdf.y=bank.y


tind=sample(1:size(mfdf)[1], size(mfdf)[1]; replace=false)

trainind=tind[1:1000]
testind=tind[1001:size(mfdf)[1]]

trmfdf=mfdf[trainind,:]

## loading neuralnet package from R
@rimport neuralnet as nnet

#term("y: yes") ~ sum(term.(split( join(Symbol.(mnames),"+"), "+")))

# fit neural network with defaults: 1 hidden layer, adaptive learning rate



### model formula
nformu=@formula(yyes~jobbluecollar+jobentrepreneur+jobhousemaid+jobmanagement+jobretired+jobselfemployed+jobservices+jobstudent+jobtechnician+jobunemployed+jobunknown+married+single+educationsecondary+educationtertiary+educationunknown+defaultyes+housingyes+loanyes+contacttelephone+contactunknown+aug+dec+feb+jan+jul+jun+mar+may+nov+oct+sep+poutcomeother+poutcomesuccess+poutcomeunknown+sbalance+sage+sprevious+scampaign)

#If output is true it computes the momdel with out transformation, good for continuous y, but if I want probabilitys I need to put outpus as false
nmodel = nnet.neuralnet(nformu,data=trmfdf,hidden=1,threshold = 0.01,  algorithm = "rprop+",var"linear.output"=true);

nmodel["result.matrix"]
@rimport base as rbase
rbase.plot(nmodel)

## changing hidden nodes and back propgation algorithm

nformu1=@formula(sbalance~jobbluecollar+jobentrepreneur+jobhousemaid+jobmanagement+jobretired+jobselfemployed+jobservices+jobstudent+jobtechnician+jobunemployed+jobunknown+married+single+educationsecondary+educationtertiary+educationunknown+defaultyes+housingyes+loanyes+contacttelephone+contactunknown+aug+dec+feb+jan+jul+jun+mar+may+nov+oct+sep+poutcomeother+poutcomesuccess+poutcomeunknown+sage+sprevious+scampaign)

#Model 0
nmodel1 = nnet.neuralnet(nformu1,data=trmfdf,hidden=5,var"linear.output"=true);

nmodel1["result.matrix"]
#@rimport base as rbase
rbase.plot(nmodel1)

# partial plots
nnet.gwplot(nmodel1, var"selected.covariate"="sage")

#Model 
nmodel1 = nnet.neuralnet(nformu1,data=trmfdf,hidden=8,var"linear.output"=true);

# did not run yet : backprop
nmodel2 = nnet.neuralnet(nformu,data=trmfdf,algorithm="backprop", learningrate=0.001)

nmodel2["result.matrix"]
#@rimport base as rbase
rbase.plot(nmodel2)
#






##
nmodel3 = nnet.neuralnet(nformu,data=trmfdf,hidden=[5,5],var"linear.output"=false);

nmodel3["result.matrix"]
#@rimport base as rbase
rbase.plot(nmodel3)



######################################################
##### predictions on test Data
##########################################################

#checkpred=nnet.prediction(nmodel1);
checkpred=nnet.compute(nmodel1,trmfdf, rep=1);

testmfdf=mfdf[testind,:]



# categorical outcome
tpred= nnet.compute(nmodel1, testmfdf,rep=1);
names(tpred)
a=tpred[Symbol("net.result")];
#[a[3500:3521],a[7021:7042]]

# numerical outcome

tpredn= nnet.compute(nmodel, testmfdf,rep=1);
names(tpredn)
an=tpredn[Symbol("net.result")];

rbase.summary(an)

# actual versus predicted

rbase.plot(testmfdf.sbalance, an)













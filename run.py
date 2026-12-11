import torch
import random
import json




# set up



layers = 6


nuronsPerLayer = 1024

inputLayerSize = 12288

netOutputSize = 48

temp = .2

letters = 'abcdefghijklmnopqrstuvwxyz1234567890?!.()-+@/:; '



# funcs

GPU = torch.device('mps')




def setRandModel():

    global inputLayer, hWeights, iWeights, weights, bias, Outputs, netOutWeights, netOutBias, netOut

    inputLayer = torch.zeros(inputLayerSize, device=GPU) * .5 - .25

    weights = [torch.rand(nuronsPerLayer, inputLayerSize, device=GPU)* .5 - .25] + [torch.rand(nuronsPerLayer, nuronsPerLayer, device=GPU)* .5 - .25 for _ in range(layers - 1)]

    bias = torch.rand(layers, nuronsPerLayer, device=GPU)* .5 - .25

    Outputs = torch.zeros(layers, nuronsPerLayer, device=GPU)

    netOutWeights = torch.rand(netOutputSize, nuronsPerLayer, device=GPU)* .5 - .25
    
    netOutBias = torch.rand(netOutputSize, device=GPU)* .5 - .25

    netOut = torch.zeros(netOutputSize, device=GPU)
        




def setUpModel(inputLayerNEW, weightsNEW, biasNEW, OutputsNEW, netOutWeightsNEW, netOutBiasNEW, netOutNEW):

    global inputLayer, weights, bias, Outputs, netOutWeights, netOutBias, netOut


    inputLayer = torch.tensor(inputLayerNEW, dtype=torch.float32, device=GPU)

    weights = [torch.tensor(x, dtype=torch.float32, device=GPU) for x in weightsNEW]

    bias = torch.tensor(biasNEW, dtype=torch.float32, device=GPU)

    Outputs = torch.tensor(OutputsNEW, dtype=torch.float32, device=GPU)

    netOutWeights = torch.tensor(netOutWeightsNEW, dtype=torch.float32, device=GPU)

    netOutBias = torch.tensor(netOutBiasNEW, dtype=torch.float32, device=GPU)

    netOut = torch.tensor(netOutNEW, dtype=torch.float32, device=GPU)



 
def saveModel():

    global inputLayer, weights, bias, Outputs, netOutWeights, netOutBias, netOut



    modelData = inputLayer.tolist(),[x.tolist() for x in weights], bias.tolist(),Outputs.tolist(),netOutWeights.tolist() ,netOutBias.tolist(),netOut.tolist()

    with open('model.txt', 'w', encoding='utf-8') as model:

        json.dump(modelData, model)




def loadModel():

    with open('model.txt', 'r', encoding='utf-8') as modelFile:




        model = json.load(modelFile)

        setUpModel(model[0], model[1], model[2], model[3], model[4], model[5], model[6])




def runLayer(layerWeights, layerBias, prevLayerOutputs, outputLocation):


    outputLocation.copy_(

        torch.relu(layerWeights @ prevLayerOutputs + layerBias)


    )
    
def runNetwork():

    for l in range(layers + 1):

        if l == 0:
            runLayer(weights[0], bias[0], inputLayer, Outputs[0])

        elif l == (layers):

            runLayer(netOutWeights, netOutBias, Outputs[layers - 1], netOut)

            netOut.copy_(

                netOutWeights @ Outputs[layers-1] + netOutBias + ((torch.rand_like(netOut) * 2 - 1) * temp)

            )

        else:

            runLayer(weights[l], bias[l], Outputs[l - 1], Outputs[l])


def Encode(text):

    global inputLayer


    currentOut = torch.zeros(inputLayerSize, device=GPU)

    for c in range(len(text)):
        numb = letters.index(text[c])

        theLen = inputLayerSize - (len(text) * len(letters))

        for count in range(len(letters)):


            theCount = count + theLen 


            if count == numb:
                currentOut[(c * len(letters)) + theCount] = 1
            else:
                currentOut[(c * len(letters)) + theCount] = 0

    inputLayer = currentOut
        





print('loading model')

loadModel()
#setRandModel()
#saveModel()

print('model loaded')






def run(localReq):
    
    ans = ""
    for i in range(70):

        Encode(localReq)

            
        runNetwork()

        theNetworkOutput = netOut.tolist()

        theLett = letters[theNetworkOutput.index(max(theNetworkOutput))]

        localReq += theLett

        ans += theLett



        if localReq[-1] == '!' or localReq[-1] == '.' or localReq[-1] == '?':
            break



    return ans



while True:
    req = ('user: ' + input('what would you like to ask: ') + ' ai:')
    print(run(req))




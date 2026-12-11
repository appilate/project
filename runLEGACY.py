import random


# set up


def randNumb():
    return ((random.random() / 2) - .25)



layers = 24


nuronsPerLayer = 1028

inputLayerSize = 2400

netOutputSize = 60


letters = 'abcdefghijklmnopqrstuvwxyz1234567890!.()<>-+_`~?@$%^&*/\|:; '



# funcs






def setRandModel():

    global inputLayer, hWeights, iWeights, weights, bias, Outputs, netOutWeights, netOutBias, netOut


    inputLayer = [0 for _ in range(inputLayerSize)]

    hWeights = [[[randNumb() for _ in range(nuronsPerLayer)] for _ in range(nuronsPerLayer)] for _ in range(layers - 1)]

    iWeights  = [[randNumb() for _ in range(inputLayerSize)] for _ in range(nuronsPerLayer)]

    weights = [iWeights] + hWeights

    bias = [[randNumb() for _ in range(nuronsPerLayer)]for _ in range(layers)]

    Outputs = [[0 for _ in range(nuronsPerLayer)]for _ in range(layers)]

    netOutWeights = [[randNumb() for _ in range(nuronsPerLayer)]for _ in range(netOutputSize)]

    netOutBias = [randNumb() for _ in range(netOutputSize)]

    netOut = [0 for _ in range(netOutputSize)]
        






def ReLU(numb):

    return max(numb, 0)




def rNeron(theWeights, theBias, prevLayerOutputs):

    runningOutput = 0

    for n in range(len(prevLayerOutputs)):

        runningOutput += (prevLayerOutputs[n] * theWeights[n])

    runningOutput += theBias

    return ReLU(runningOutput)




def runLayer(layerWeights, layerBias, prevLayerOutputs, outputLocation):

    for n in range(len(layerWeights)):

        outputLocation[n] = rNeron(layerWeights[n], layerBias[n], prevLayerOutputs) 
    
def runNetwork():

    for l in range(layers + 1):

        if l == 0:
            runLayer(weights[0], bias[0], inputLayer, Outputs[0])

        elif l == (layers):

            runLayer(netOutWeights, netOutBias, Outputs[layers - 1], netOut)

        else:

            runLayer(weights[l], bias[l], Outputs[l - 1], Outputs[l])


def Encode(text):

    global inputLayer


    currentOut = [0 for c in range(len(inputLayer))]

    for c in range(len(text)):
        numb = letters.index(text[c])

        for count in range(len(letters)):
            if count == numb:
                currentOut[(c * len(letters)) + count] = 1
            else:
                currentOut[(c * len(letters)) + count] = 0

    inputLayer = [currentOut]
        





    

setRandModel()
        
print(1)
runNetwork()
print(2)

Encode('hello! how are you doing today?')


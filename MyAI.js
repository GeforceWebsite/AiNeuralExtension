
(function (Scratch) {
    "use strict";

    class MyAI {
        getInfo() {
            return {
                id: "myai",
                name: "My AI",
                color1: "#3978C5",
                color2: "#285B9B",
                color3: "#194477",
                blocks: [
                    // Original neural-network blocks.
                    {
                        opcode: "calculateNeuron",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "calculate neuron x1 [X1] x2 [X2] w1 [W1] w2 [W2] bias [BIAS]",
                        arguments: {
                            X1: { type: Scratch.ArgumentType.NUMBER, defaultValue: 1 },
                            X2: { type: Scratch.ArgumentType.NUMBER, defaultValue: 1 },
                            W1: { type: Scratch.ArgumentType.NUMBER, defaultValue: 1 },
                            W2: { type: Scratch.ArgumentType.NUMBER, defaultValue: 1 },
                            BIAS: { type: Scratch.ArgumentType.NUMBER, defaultValue: 0 }
                        }
                    },
                    {
                        opcode: "relu",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "ReLU [X]",
                        arguments: { X: { type: Scratch.ArgumentType.NUMBER, defaultValue: 0 } }
                    },
                    {
                        opcode: "sigmoid",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "sigmoid [X]",
                        arguments: { X: { type: Scratch.ArgumentType.NUMBER, defaultValue: 0 } }
                    },
                    {
                        opcode: "tanh",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "tanh [X]",
                        arguments: { X: { type: Scratch.ArgumentType.NUMBER, defaultValue: 0 } }
                    },
                    {
                        opcode: "calculateLayer",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "calculate layer inputs [INPUTS] weights [WEIGHTS] biases [BIASES] activation [ACTIVATION]",
                        arguments: {
                            INPUTS: { type: Scratch.ArgumentType.STRING, defaultValue: "[1,2]" },
                            WEIGHTS: { type: Scratch.ArgumentType.STRING, defaultValue: "[[1,1]]" },
                            BIASES: { type: Scratch.ArgumentType.STRING, defaultValue: "[0]" },
                            ACTIVATION: { type: Scratch.ArgumentType.STRING, defaultValue: "relu" }
                        }
                    },
                    {
                        opcode: "calculateNetwork",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "calculate network inputs [INPUTS] layers [LAYERS]",
                        arguments: {
                            INPUTS: { type: Scratch.ArgumentType.STRING, defaultValue: "[1,2]" },
                            LAYERS: { type: Scratch.ArgumentType.STRING, defaultValue: "[]" }
                        }
                    },
                    {
                        opcode: "calculateMSE",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "calculate MSE target [TARGET] prediction [PREDICTION]",
                        arguments: {
                            TARGET: { type: Scratch.ArgumentType.STRING, defaultValue: "[1]" },
                            PREDICTION: { type: Scratch.ArgumentType.STRING, defaultValue: "[0]" }
                        }
                    },
                    {
                        opcode: "calculateMAE",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "calculate MAE target [TARGET] prediction [PREDICTION]",
                        arguments: {
                            TARGET: { type: Scratch.ArgumentType.STRING, defaultValue: "[1]" },
                            PREDICTION: { type: Scratch.ArgumentType.STRING, defaultValue: "[0]" }
                        }
                    },
                    {
                        opcode: "calculateMSEDerivative",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "calculate MSE derivative target [TARGET] prediction [PREDICTION]",
                        arguments: {
                            TARGET: { type: Scratch.ArgumentType.STRING, defaultValue: "[1]" },
                            PREDICTION: { type: Scratch.ArgumentType.STRING, defaultValue: "[0]" }
                        }
                    },
                    {
                        opcode: "calculateMAEDerivative",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "calculate MAE derivative target [TARGET] prediction [PREDICTION]",
                        arguments: {
                            TARGET: { type: Scratch.ArgumentType.STRING, defaultValue: "[1]" },
                            PREDICTION: { type: Scratch.ArgumentType.STRING, defaultValue: "[0]" }
                        }
                    },
                    {
                        opcode: "calculateBackpropagation",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "calculate backpropagation inputs [INPUTS] layers [LAYERS] target [TARGET]",
                        arguments: {
                            INPUTS: { type: Scratch.ArgumentType.STRING, defaultValue: "[1]" },
                            LAYERS: { type: Scratch.ArgumentType.STRING, defaultValue: "[]" },
                            TARGET: { type: Scratch.ArgumentType.STRING, defaultValue: "[1]" }
                        }
                    },
                    {
                        opcode: "trainNetwork",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "train network inputs [INPUTS] layers [LAYERS] target [TARGET] learning rate [RATE]",
                        arguments: {
                            INPUTS: { type: Scratch.ArgumentType.STRING, defaultValue: "[1]" },
                            LAYERS: { type: Scratch.ArgumentType.STRING, defaultValue: "[]" },
                            TARGET: { type: Scratch.ArgumentType.STRING, defaultValue: "[1]" },
                            RATE: { type: Scratch.ArgumentType.NUMBER, defaultValue: 0.01 }
                        }
                    },
                    {
                        opcode: "trainDataset",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "train dataset layers [LAYERS] examples [EXAMPLES] epochs [EPOCHS] learning rate [RATE]",
                        arguments: {
                            LAYERS: { type: Scratch.ArgumentType.STRING, defaultValue: "[]" },
                            EXAMPLES: { type: Scratch.ArgumentType.STRING, defaultValue: '[{"inputs":[1],"target":[2]}]' },
                            EPOCHS: { type: Scratch.ArgumentType.NUMBER, defaultValue: 10 },
                            RATE: { type: Scratch.ArgumentType.NUMBER, defaultValue: 0.01 }
                        }
                    },

                    // Text and vocabulary blocks from Version 0.6A.
                    {
                        opcode: "tokenizeText",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "tokenize text [TEXT]",
                        arguments: { TEXT: { type: Scratch.ArgumentType.STRING, defaultValue: "Hello, how are you?" } }
                    },
                    {
                        opcode: "createVocabulary",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "create vocabulary from text [TEXT]",
                        arguments: { TEXT: { type: Scratch.ArgumentType.STRING, defaultValue: "Hello, how are you?" } }
                    },
                    {
                        opcode: "addToVocabulary",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "add text [TEXT] to vocabulary [VOCAB]",
                        arguments: {
                            TEXT: { type: Scratch.ArgumentType.STRING, defaultValue: "I am learning." },
                            VOCAB: { type: Scratch.ArgumentType.STRING, defaultValue: '{"tokens":["<PAD>","<UNK>","<BOS>","<EOS>"]}' }
                        }
                    },
                    {
                        opcode: "encodeText",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "encode text [TEXT] with vocabulary [VOCAB]",
                        arguments: {
                            TEXT: { type: Scratch.ArgumentType.STRING, defaultValue: "Hello, how are you?" },
                            VOCAB: { type: Scratch.ArgumentType.STRING, defaultValue: '{"tokens":["<PAD>","<UNK>","<BOS>","<EOS>","hello",",","how","are","you","?"]}' }
                        }
                    },
                    {
                        opcode: "decodeTokens",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "decode tokens [TOKENS] with vocabulary [VOCAB]",
                        arguments: {
                            TOKENS: { type: Scratch.ArgumentType.STRING, defaultValue: "[2,4,5,6,7,8,9,3]" },
                            VOCAB: { type: Scratch.ArgumentType.STRING, defaultValue: '{"tokens":["<PAD>","<UNK>","<BOS>","<EOS>","hello",",","how","are","you","?"]}' }
                        }
                    },
                    {
                        opcode: "vocabularySize",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "vocabulary size [VOCAB]",
                        arguments: { VOCAB: { type: Scratch.ArgumentType.STRING, defaultValue: '{"tokens":["<PAD>","<UNK>","<BOS>","<EOS>"]}' } }
                    },

                    // New trainable embedding blocks in Version 0.6B.
                    {
                        opcode: "createEmbeddings",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "create embeddings vocabulary [VOCAB] dimensions [DIMENSIONS] seed [SEED]",
                        arguments: {
                            VOCAB: { type: Scratch.ArgumentType.STRING, defaultValue: '{"tokens":["<PAD>","<UNK>","<BOS>","<EOS>","hello","world"]}' },
                            DIMENSIONS: { type: Scratch.ArgumentType.NUMBER, defaultValue: 8 },
                            SEED: { type: Scratch.ArgumentType.NUMBER, defaultValue: 42 }
                        }
                    },
                    {
                        opcode: "extendEmbeddings",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "extend embedding table [EMBEDDINGS] to vocabulary [VOCAB] seed [SEED]",
                        arguments: {
                            EMBEDDINGS: { type: Scratch.ArgumentType.STRING, defaultValue: '{"vocabularySize":6,"dimensions":2,"tokens":["<PAD>","<UNK>","<BOS>","<EOS>","hello","world"],"values":[[0,0],[0,0],[0,0],[0,0],[0.1,0.2],[0.3,0.4]]}' },
                            VOCAB: { type: Scratch.ArgumentType.STRING, defaultValue: '{"tokens":["<PAD>","<UNK>","<BOS>","<EOS>","hello","world","new"]}' },
                            SEED: { type: Scratch.ArgumentType.NUMBER, defaultValue: 42 }
                        }
                    },
                    {
                        opcode: "lookupEmbeddings",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "look up embeddings token IDs [TOKENS] table [EMBEDDINGS]",
                        arguments: {
                            TOKENS: { type: Scratch.ArgumentType.STRING, defaultValue: "[4,5]" },
                            EMBEDDINGS: { type: Scratch.ArgumentType.STRING, defaultValue: '{"vocabularySize":6,"dimensions":2,"tokens":["<PAD>","<UNK>","<BOS>","<EOS>","hello","world"],"values":[[0,0],[0,0],[0,0],[0,0],[0.1,0.2],[0.3,0.4]]}' }
                        }
                    },
                    {
                        opcode: "averageEmbeddings",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "average embeddings token IDs [TOKENS] table [EMBEDDINGS]",
                        arguments: {
                            TOKENS: { type: Scratch.ArgumentType.STRING, defaultValue: "[4,5]" },
                            EMBEDDINGS: { type: Scratch.ArgumentType.STRING, defaultValue: '{"vocabularySize":6,"dimensions":2,"tokens":["<PAD>","<UNK>","<BOS>","<EOS>","hello","world"],"values":[[0,0],[0,0],[0,0],[0,0],[0.1,0.2],[0.3,0.4]]}' }
                        }
                    },
                    {
                        opcode: "updateEmbeddings",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "update embedding table [EMBEDDINGS] token IDs [TOKENS] gradients [GRADIENTS] learning rate [RATE]",
                        arguments: {
                            EMBEDDINGS: { type: Scratch.ArgumentType.STRING, defaultValue: '{"vocabularySize":6,"dimensions":2,"tokens":["<PAD>","<UNK>","<BOS>","<EOS>","hello","world"],"values":[[0,0],[0,0],[0,0],[0,0],[0.1,0.2],[0.3,0.4]]}' },
                            TOKENS: { type: Scratch.ArgumentType.STRING, defaultValue: "[4]" },
                            GRADIENTS: { type: Scratch.ArgumentType.STRING, defaultValue: "[[0.5,-0.5]]" },
                            RATE: { type: Scratch.ArgumentType.NUMBER, defaultValue: 0.1 }
                        }
                    }
                ]
            };
        }

        // --------------------------------------------------
        // GENERAL HELPERS
        // --------------------------------------------------

        parseJSON(value, name) {
            try {
                return JSON.parse(value);
            } catch (error) {
                throw new Error(name + " must contain valid JSON.");
            }
        }

        numberArray(value, name) {
            if (!Array.isArray(value) || value.length === 0) {
                throw new Error(name + " must be a non-empty number array.");
            }
            for (const number of value) {
                if (typeof number !== "number" || !Number.isFinite(number)) {
                    throw new Error(name + " must contain only finite numbers.");
                }
            }
            return value;
        }

        copyLayers(layers) {
            return JSON.parse(JSON.stringify(layers));
        }

        report(callback) {
            try {
                return JSON.stringify(callback());
            } catch (error) {
                return JSON.stringify({ error: error.message || "An unknown error occurred." });
            }
        }

        // --------------------------------------------------
        // ACTIVATION FUNCTIONS
        // --------------------------------------------------

        activate(value, activation) {
            switch (activation || "none") {
                case "relu": return Math.max(0, value);
                case "sigmoid":
                    if (value >= 0) return 1 / (1 + Math.exp(-value));
                    const exp = Math.exp(value);
                    return exp / (1 + exp);
                case "tanh": return Math.tanh(value);
                case "none":
                case "linear": return value;
                default: throw new Error("Unknown activation: " + activation);
            }
        }

        activationDerivative(z, output, activation) {
            switch (activation || "none") {
                case "relu": return z > 0 ? 1 : 0;
                case "sigmoid": return output * (1 - output);
                case "tanh": return 1 - output * output;
                case "none":
                case "linear": return 1;
                default: throw new Error("Unknown activation: " + activation);
            }
        }

        // --------------------------------------------------
        // NETWORK VALIDATION
        // --------------------------------------------------

        validateLayers(layers, inputCount) {
            if (!Array.isArray(layers) || layers.length === 0) {
                throw new Error("Layers must be a non-empty array.");
            }

            let expectedInputs = inputCount;

            for (let layerIndex = 0; layerIndex < layers.length; layerIndex++) {
                const layer = layers[layerIndex];
                if (!layer || typeof layer !== "object") {
                    throw new Error("Layer " + layerIndex + " is invalid.");
                }
                if (!Array.isArray(layer.weights) || layer.weights.length === 0) {
                    throw new Error("Layer " + layerIndex + " needs weights.");
                }
                if (!Array.isArray(layer.biases) || layer.biases.length !== layer.weights.length) {
                    throw new Error("Layer " + layerIndex + " has an incorrect number of biases.");
                }

                const activation = layer.activation || "none";
                if (!["none", "linear", "relu", "sigmoid", "tanh"].includes(activation)) {
                    throw new Error("Unsupported activation: " + activation);
                }

                for (let neuron = 0; neuron < layer.weights.length; neuron++) {
                    const weights = layer.weights[neuron];
                    if (!Array.isArray(weights) || weights.length !== expectedInputs) {
                        throw new Error("Layer " + layerIndex + " neuron " + neuron + " has the wrong number of weights.");
                    }
                    for (const weight of weights) {
                        if (typeof weight !== "number" || !Number.isFinite(weight)) {
                            throw new Error("Weights must be finite numbers.");
                        }
                    }
                    if (typeof layer.biases[neuron] !== "number" || !Number.isFinite(layer.biases[neuron])) {
                        throw new Error("Biases must be finite numbers.");
                    }
                }
                expectedInputs = layer.weights.length;
            }
            return true;
        }

        // --------------------------------------------------
        // FORWARD PROPAGATION
        // --------------------------------------------------

        layerForward(inputs, weights, biases, activation) {
            this.numberArray(inputs, "Inputs");
            if (!Array.isArray(weights) || weights.length === 0) {
                throw new Error("Weights must be a non-empty array.");
            }
            if (!Array.isArray(biases) || biases.length !== weights.length) {
                throw new Error("Bias count must match neuron count.");
            }

            const outputs = [];
            for (let neuron = 0; neuron < weights.length; neuron++) {
                if (!Array.isArray(weights[neuron]) || weights[neuron].length !== inputs.length) {
                    throw new Error("The number of weights must match the inputs.");
                }
                let z = biases[neuron];
                for (let i = 0; i < inputs.length; i++) z += inputs[i] * weights[neuron][i];
                outputs.push(this.activate(z, activation));
            }
            return outputs;
        }

        forward(inputs, layers) {
            this.numberArray(inputs, "Inputs");
            this.validateLayers(layers, inputs.length);
            let current = inputs.slice();
            for (const layer of layers) {
                current = this.layerForward(current, layer.weights, layer.biases, layer.activation || "none");
            }
            return current;
        }

        forwardWithCache(inputs, layers) {
            this.numberArray(inputs, "Inputs");
            this.validateLayers(layers, inputs.length);
            const activations = [inputs.slice()];
            const zValues = [];
            let current = inputs.slice();

            for (const layer of layers) {
                const layerZ = [];
                const layerOutputs = [];
                const activation = layer.activation || "none";

                for (let neuron = 0; neuron < layer.weights.length; neuron++) {
                    let z = layer.biases[neuron];
                    for (let i = 0; i < current.length; i++) z += current[i] * layer.weights[neuron][i];
                    layerZ.push(z);
                    layerOutputs.push(this.activate(z, activation));
                }
                zValues.push(layerZ);
                activations.push(layerOutputs);
                current = layerOutputs;
            }
            return { predictions: current, activations, zValues };
        }

        // --------------------------------------------------
        // LOSS FUNCTIONS
        // --------------------------------------------------

        mse(target, prediction) {
            this.numberArray(target, "Target");
            this.numberArray(prediction, "Prediction");
            if (target.length !== prediction.length) throw new Error("Target and prediction sizes must match.");
            let total = 0;
            for (let i = 0; i < target.length; i++) {
                const difference = prediction[i] - target[i];
                total += difference * difference;
            }
            return total / target.length;
        }

        mae(target, prediction) {
            this.numberArray(target, "Target");
            this.numberArray(prediction, "Prediction");
            if (target.length !== prediction.length) throw new Error("Target and prediction sizes must match.");
            let total = 0;
            for (let i = 0; i < target.length; i++) total += Math.abs(prediction[i] - target[i]);
            return total / target.length;
        }

        mseDerivative(target, prediction) {
            this.numberArray(target, "Target");
            this.numberArray(prediction, "Prediction");
            if (target.length !== prediction.length) throw new Error("Target and prediction sizes must match.");
            return prediction.map((value, i) => (2 * (value - target[i])) / target.length);
        }

        maeDerivative(target, prediction) {
            this.numberArray(target, "Target");
            this.numberArray(prediction, "Prediction");
            if (target.length !== prediction.length) throw new Error("Target and prediction sizes must match.");
            return prediction.map((value, i) => {
                const difference = value - target[i];
                if (difference > 0) return 1 / target.length;
                if (difference < 0) return -1 / target.length;
                return 0;
            });
        }

        // --------------------------------------------------
        // BACKPROPAGATION
        // --------------------------------------------------

        backpropagation(inputs, layers, target) {
            this.numberArray(target, "Target");
            const cache = this.forwardWithCache(inputs, layers);
            const predictions = cache.predictions;
            if (target.length !== predictions.length) throw new Error("Target size must match network output size.");

            const layerCount = layers.length;
            const deltas = new Array(layerCount);
            const last = layerCount - 1;
            deltas[last] = [];
            const outputActivation = layers[last].activation || "none";

            for (let neuron = 0; neuron < predictions.length; neuron++) {
                const lossDerivative = (2 * (predictions[neuron] - target[neuron])) / predictions.length;
                const derivative = this.activationDerivative(cache.zValues[last][neuron], predictions[neuron], outputActivation);
                deltas[last][neuron] = lossDerivative * derivative;
            }

            for (let layerIndex = last - 1; layerIndex >= 0; layerIndex--) {
                const layer = layers[layerIndex];
                const nextLayer = layers[layerIndex + 1];
                const activation = layer.activation || "none";
                deltas[layerIndex] = [];

                for (let neuron = 0; neuron < layer.weights.length; neuron++) {
                    let error = 0;
                    for (let nextNeuron = 0; nextNeuron < nextLayer.weights.length; nextNeuron++) {
                        error += nextLayer.weights[nextNeuron][neuron] * deltas[layerIndex + 1][nextNeuron];
                    }
                    const derivative = this.activationDerivative(
                        cache.zValues[layerIndex][neuron],
                        cache.activations[layerIndex + 1][neuron],
                        activation
                    );
                    deltas[layerIndex][neuron] = error * derivative;
                }
            }

            const weightGradients = [];
            const biasGradients = [];
            for (let layerIndex = 0; layerIndex < layerCount; layerIndex++) {
                const layerWeightGradients = [];
                const layerBiasGradients = [];
                const previousOutputs = cache.activations[layerIndex];

                for (let neuron = 0; neuron < layers[layerIndex].weights.length; neuron++) {
                    const neuronGradients = [];
                    for (let inputIndex = 0; inputIndex < previousOutputs.length; inputIndex++) {
                        neuronGradients.push(deltas[layerIndex][neuron] * previousOutputs[inputIndex]);
                    }
                    layerWeightGradients.push(neuronGradients);
                    layerBiasGradients.push(deltas[layerIndex][neuron]);
                }
                weightGradients.push(layerWeightGradients);
                biasGradients.push(layerBiasGradients);
            }

            return {
                predictions,
                loss: this.mse(target, predictions),
                weightGradients,
                biasGradients
            };
        }

        // --------------------------------------------------
        // GRADIENT DESCENT AND DATASET TRAINING
        // --------------------------------------------------

        trainOne(inputs, layers, target, learningRate) {
            if (typeof learningRate !== "number" || !Number.isFinite(learningRate) || learningRate < 0) {
                throw new Error("Learning rate must be a finite, nonnegative number.");
            }
            const result = this.backpropagation(inputs, layers, target);
            const updatedLayers = this.copyLayers(layers);

            for (let layerIndex = 0; layerIndex < updatedLayers.length; layerIndex++) {
                for (let neuron = 0; neuron < updatedLayers[layerIndex].weights.length; neuron++) {
                    for (let weightIndex = 0; weightIndex < updatedLayers[layerIndex].weights[neuron].length; weightIndex++) {
                        updatedLayers[layerIndex].weights[neuron][weightIndex] -=
                            learningRate * result.weightGradients[layerIndex][neuron][weightIndex];
                    }
                    updatedLayers[layerIndex].biases[neuron] -= learningRate * result.biasGradients[layerIndex][neuron];
                }
            }
            this.validateLayers(updatedLayers, inputs.length);
            return {
                updatedLayers,
                predictions: result.predictions,
                loss: result.loss,
                weightGradients: result.weightGradients,
                biasGradients: result.biasGradients,
                learningRate
            };
        }

        evaluateDataset(layers, examples) {
            let totalLoss = 0;
            for (const example of examples) {
                const prediction = this.forward(example.inputs, layers);
                totalLoss += this.mse(example.target, prediction);
            }
            return totalLoss / examples.length;
        }

        validateDataset(layers, examples) {
            if (!Array.isArray(examples) || examples.length === 0) {
                throw new Error("Examples must be a non-empty array.");
            }
            for (let i = 0; i < examples.length; i++) {
                const example = examples[i];
                if (!example || typeof example !== "object") throw new Error("Example " + i + " is invalid.");
                this.numberArray(example.inputs, "Example " + i + " inputs");
                this.numberArray(example.target, "Example " + i + " target");
                const prediction = this.forward(example.inputs, layers);
                if (prediction.length !== example.target.length) {
                    throw new Error("Example " + i + " target size does not match the network output.");
                }
            }
        }

        trainOnDataset(layers, examples, epochs, learningRate) {
            if (!Number.isInteger(epochs) || epochs < 1 || epochs > 10000) {
                throw new Error("Epochs must be a whole number from 1 to 10000.");
            }
            if (typeof learningRate !== "number" || !Number.isFinite(learningRate) || learningRate < 0) {
                throw new Error("Learning rate must be a finite, nonnegative number.");
            }
            if (!Array.isArray(examples) || examples.length === 0) {
                throw new Error("Examples must be a non-empty array.");
            }

            let currentLayers = this.copyLayers(layers);
            this.validateDataset(currentLayers, examples);
            const initialLoss = this.evaluateDataset(currentLayers, examples);
            const lossHistory = [];

            for (let epoch = 0; epoch < epochs; epoch++) {
                for (const example of examples) {
                    const result = this.trainOne(example.inputs, currentLayers, example.target, learningRate);
                    currentLayers = result.updatedLayers;
                }
                const epochLoss = this.evaluateDataset(currentLayers, examples);
                if (!Number.isFinite(epochLoss)) throw new Error("Training produced an invalid loss.");
                lossHistory.push(epochLoss);
            }

            return {
                trainedLayers: currentLayers,
                epochs,
                learningRate,
                examplesTrained: examples.length * epochs,
                initialLoss,
                finalLoss: lossHistory[lossHistory.length - 1],
                lossHistory
            };
        }

        // --------------------------------------------------
        // TEXT TOKENIZER AND VOCABULARY
        // --------------------------------------------------

        get specialTokens() {
            return ["<PAD>", "<UNK>", "<BOS>", "<EOS>"];
        }

        tokenize(text) {
            if (typeof text !== "string") throw new Error("Text must be a string.");
            const normalized = text.normalize("NFKC").toLowerCase();
            const matches = normalized.match(/[\p{L}\p{N}]+(?:['’][\p{L}\p{N}]+)*|[^\s\p{L}\p{N}]/gu);
            return matches || [];
        }

        validateVocabulary(vocabulary) {
            if (!vocabulary || typeof vocabulary !== "object" || !Array.isArray(vocabulary.tokens)) {
                throw new Error('Vocabulary must look like {"tokens":[...]} .');
            }
            const special = this.specialTokens;
            if (vocabulary.tokens.length < special.length) throw new Error("Vocabulary is missing special tokens.");
            for (let i = 0; i < special.length; i++) {
                if (vocabulary.tokens[i] !== special[i]) {
                    throw new Error("Vocabulary special tokens must occupy IDs 0 through 3.");
                }
            }
            const seen = new Set();
            for (const token of vocabulary.tokens) {
                if (typeof token !== "string" || token.length === 0) throw new Error("Vocabulary tokens must be non-empty strings.");
                if (seen.has(token)) throw new Error("Vocabulary contains a duplicate token: " + token);
                seen.add(token);
            }
            return true;
        }

        createVocabularyFromText(text) {
            const words = this.tokenize(text);
            const tokens = this.specialTokens.slice();
            const seen = new Set(tokens);
            for (const word of words) {
                if (!seen.has(word)) {
                    tokens.push(word);
                    seen.add(word);
                }
            }
            return { tokens };
        }

        addTextToVocabulary(text, vocabulary) {
            this.validateVocabulary(vocabulary);
            const words = this.tokenize(text);
            const updatedTokens = vocabulary.tokens.slice();
            const seen = new Set(updatedTokens);
            for (const word of words) {
                if (!seen.has(word)) {
                    updatedTokens.push(word);
                    seen.add(word);
                }
            }
            return { tokens: updatedTokens };
        }

        getTokenID(token, vocabulary) {
            const id = vocabulary.tokens.indexOf(token);
            return id === -1 ? 1 : id;
        }

        encodeTextToIDs(text, vocabulary) {
            this.validateVocabulary(vocabulary);
            const words = this.tokenize(text);
            const ids = [2];
            for (const word of words) ids.push(this.getTokenID(word, vocabulary));
            ids.push(3);
            return ids;
        }

        decodeIDsToText(ids, vocabulary) {
            this.validateVocabulary(vocabulary);
            if (!Array.isArray(ids)) throw new Error("Token IDs must be an array.");
            const decodedTokens = [];
            for (const id of ids) {
                if (!Number.isInteger(id)) throw new Error("Every token ID must be a whole number.");
                if (id < 0 || id >= vocabulary.tokens.length) throw new Error("Token ID " + id + " is outside the vocabulary.");
                const token = vocabulary.tokens[id];
                if (token === "<PAD>" || token === "<BOS>") continue;
                if (token === "<EOS>") break;
                decodedTokens.push(token);
            }
            return decodedTokens.join(" ")
                .replace(/\s+([,.;:!?%])/gu, "$1")
                .replace(/([([{])\s+/gu, "$1")
                .replace(/\s+([)\]}])/gu, "$1");
        }

        // --------------------------------------------------
        // EMBEDDING TABLES
        // --------------------------------------------------

        // Deterministic pseudo-random generator. The same seed gives the
        // same initial embedding table, which makes experiments repeatable.
        seededRandom(seed) {
            let state = seed >>> 0;
            return function () {
                state = (state + 0x6D2B79F5) >>> 0;
                let value = state;
                value = Math.imul(value ^ (value >>> 15), value | 1);
                value ^= value + Math.imul(value ^ (value >>> 7), value | 61);
                return ((value ^ (value >>> 14)) >>> 0) / 4294967296;
            };
        }

        // Checks that an embedding table matches its declared dimensions.
        validateEmbeddings(table) {
            if (!table || typeof table !== "object" || !Array.isArray(table.values)) {
                throw new Error('Embedding table must contain a "values" array.');
            }
            if (!Number.isInteger(table.vocabularySize) || table.vocabularySize < 1) {
                throw new Error("Embedding vocabularySize must be a positive whole number.");
            }
            if (!Number.isInteger(table.dimensions) || table.dimensions < 1) {
                throw new Error("Embedding dimensions must be a positive whole number.");
            }
            if (!Array.isArray(table.tokens) || table.tokens.length !== table.vocabularySize) {
                throw new Error("Embedding table must store one token name per row.");
            }
            if (table.values.length !== table.vocabularySize) {
                throw new Error("Embedding row count must equal vocabularySize.");
            }
            for (let i = 0; i < table.tokens.length; i++) {
                if (typeof table.tokens[i] !== "string" || table.tokens[i].length === 0) {
                    throw new Error("Embedding table token names must be non-empty strings.");
                }
            }
            for (let row = 0; row < table.values.length; row++) {
                if (!Array.isArray(table.values[row]) || table.values[row].length !== table.dimensions) {
                    throw new Error("Embedding row " + row + " has the wrong dimensions.");
                }
                for (const value of table.values[row]) {
                    if (typeof value !== "number" || !Number.isFinite(value)) {
                        throw new Error("Embedding values must be finite numbers.");
                    }
                }
            }
            return true;
        }

        // Creates one vector for every token in the vocabulary.
        createEmbeddingTable(vocabulary, dimensions, seed) {
            this.validateVocabulary(vocabulary);
            if (!Number.isInteger(dimensions) || dimensions < 1 || dimensions > 256) {
                throw new Error("Embedding dimensions must be a whole number from 1 to 256.");
            }
            if (!Number.isFinite(seed)) throw new Error("Seed must be a finite number.");

            const vocabularySize = vocabulary.tokens.length;
            // Prevent accidentally creating an enormous table in the browser.
            if (vocabularySize * dimensions > 2000000) {
                throw new Error("Embedding table is too large. Reduce vocabulary size or dimensions.");
            }

            const random = this.seededRandom(Math.trunc(seed));
            const limit = Math.sqrt(3 / dimensions);
            const values = [];

            for (let token = 0; token < vocabularySize; token++) {
                const vector = [];

                // Keep the padding token at zero so padding adds no signal.
                if (token === 0) {
                    for (let dimension = 0; dimension < dimensions; dimension++) {
                        vector.push(0);
                    }
                } else {
                    for (let dimension = 0; dimension < dimensions; dimension++) {
                        vector.push((random() * 2 - 1) * limit);
                    }
                }
                values.push(vector);
            }

            return {
                vocabularySize,
                dimensions,
                tokens: vocabulary.tokens.slice(),
                values
            };
        }

        // Expands an existing table to match a longer vocabulary.
        // Existing vectors and token IDs are preserved exactly.
        extendEmbeddingTable(table, vocabulary, seed) {
            this.validateEmbeddings(table);
            this.validateVocabulary(vocabulary);

            if (vocabulary.tokens.length < table.vocabularySize) {
                throw new Error("The new vocabulary cannot be shorter than the existing embedding table.");
            }

            for (let i = 0; i < table.vocabularySize; i++) {
                if (vocabulary.tokens[i] !== table.tokens[i]) {
                    throw new Error("Vocabulary order changed. Existing token IDs must not be rearranged.");
                }
            }

            // Generate a full deterministic table, then restore all old rows.
            const expanded = this.createEmbeddingTable(vocabulary, table.dimensions, seed);
            for (let i = 0; i < table.vocabularySize; i++) {
                expanded.values[i] = table.values[i].slice();
            }
            return expanded;
        }

        // Retrieves the embedding vector for every requested token ID.
        lookupEmbeddingVectors(tokenIDs, table) {
            this.validateEmbeddings(table);
            if (!Array.isArray(tokenIDs) || tokenIDs.length === 0) {
                throw new Error("Token IDs must be a non-empty array.");
            }

            return tokenIDs.map(id => {
                if (!Number.isInteger(id)) throw new Error("Token IDs must be whole numbers.");
                if (id < 0 || id >= table.vocabularySize) {
                    throw new Error("Token ID " + id + " is outside the embedding table.");
                }
                return table.values[id].slice();
            });
        }

        // A simple sequence summary: average all selected token vectors.
        // This is useful for inspection and basic experiments, but it does
        // not preserve word order. The later sequence model will do that.
        averageEmbeddingVectors(tokenIDs, table) {
            const vectors = this.lookupEmbeddingVectors(tokenIDs, table);
            const result = new Array(table.dimensions).fill(0);
            for (const vector of vectors) {
                for (let i = 0; i < table.dimensions; i++) result[i] += vector[i];
            }
            for (let i = 0; i < result.length; i++) result[i] /= vectors.length;
            return result;
        }

        // Applies gradients to the rows belonging to the given token IDs.
        // Each gradient vector is dLoss/dEmbedding for that token occurrence.
        updateEmbeddingTable(table, tokenIDs, gradients, learningRate) {
            this.validateEmbeddings(table);
            if (!Array.isArray(tokenIDs) || tokenIDs.length === 0) {
                throw new Error("Token IDs must be a non-empty array.");
            }
            if (!Array.isArray(gradients) || gradients.length !== tokenIDs.length) {
                throw new Error("There must be one gradient vector per token ID.");
            }
            if (typeof learningRate !== "number" || !Number.isFinite(learningRate) || learningRate < 0) {
                throw new Error("Learning rate must be a finite, nonnegative number.");
            }

            const updated = {
                vocabularySize: table.vocabularySize,
                dimensions: table.dimensions,
                tokens: table.tokens.slice(),
                values: table.values.map(row => row.slice())
            };

            for (let i = 0; i < tokenIDs.length; i++) {
                const id = tokenIDs[i];
                if (!Number.isInteger(id) || id < 0 || id >= table.vocabularySize) {
                    throw new Error("Token ID " + id + " is outside the embedding table.");
                }
                const gradient = gradients[i];
                if (!Array.isArray(gradient) || gradient.length !== table.dimensions) {
                    throw new Error("Gradient " + i + " has the wrong dimensions.");
                }
                for (let d = 0; d < table.dimensions; d++) {
                    if (typeof gradient[d] !== "number" || !Number.isFinite(gradient[d])) {
                        throw new Error("Gradient values must be finite numbers.");
                    }
                    // The padding vector stays zero and is never trained.
                    if (id !== 0) {
                        updated.values[id][d] -= learningRate * gradient[d];
                    }
                }
            }

            this.validateEmbeddings(updated);
            return updated;
        }

        // --------------------------------------------------
        // SCRATCH BLOCK HANDLERS: ORIGINAL NETWORK
        // --------------------------------------------------

        calculateNeuron(args) {
            return Number(args.X1) * Number(args.W1) +
                Number(args.X2) * Number(args.W2) + Number(args.BIAS);
        }

        relu(args) {
            return Math.max(0, Number(args.X));
        }

        sigmoid(args) {
            const x = Number(args.X);
            if (x >= 0) return 1 / (1 + Math.exp(-x));
            const exp = Math.exp(x);
            return exp / (1 + exp);
        }

        tanh(args) {
            return Math.tanh(Number(args.X));
        }

        calculateLayer(args) {
            return this.report(() => this.layerForward(
                this.numberArray(this.parseJSON(args.INPUTS, "Inputs"), "Inputs"),
                this.parseJSON(args.WEIGHTS, "Weights"),
                this.parseJSON(args.BIASES, "Biases"),
                args.ACTIVATION
            ));
        }

        calculateNetwork(args) {
            return this.report(() => this.forward(
                this.parseJSON(args.INPUTS, "Inputs"),
                this.parseJSON(args.LAYERS, "Layers")
            ));
        }

        calculateMSE(args) {
            return this.report(() => this.mse(
                this.parseJSON(args.TARGET, "Target"),
                this.parseJSON(args.PREDICTION, "Prediction")
            ));
        }

        calculateMAE(args) {
            return this.report(() => this.mae(
                this.parseJSON(args.TARGET, "Target"),
                this.parseJSON(args.PREDICTION, "Prediction")
            ));
        }

        calculateMSEDerivative(args) {
            return this.report(() => this.mseDerivative(
                this.parseJSON(args.TARGET, "Target"),
                this.parseJSON(args.PREDICTION, "Prediction")
            ));
        }

        calculateMAEDerivative(args) {
            return this.report(() => this.maeDerivative(
                this.parseJSON(args.TARGET, "Target"),
                this.parseJSON(args.PREDICTION, "Prediction")
            ));
        }

        calculateBackpropagation(args) {
            return this.report(() => this.backpropagation(
                this.parseJSON(args.INPUTS, "Inputs"),
                this.parseJSON(args.LAYERS, "Layers"),
                this.parseJSON(args.TARGET, "Target")
            ));
        }

        trainNetwork(args) {
            return this.report(() => this.trainOne(
                this.parseJSON(args.INPUTS, "Inputs"),
                this.parseJSON(args.LAYERS, "Layers"),
                this.parseJSON(args.TARGET, "Target"),
                Number(args.RATE)
            ));
        }

        trainDataset(args) {
            return this.report(() => this.trainOnDataset(
                this.parseJSON(args.LAYERS, "Layers"),
                this.parseJSON(args.EXAMPLES, "Examples"),
                Number(args.EPOCHS),
                Number(args.RATE)
            ));
        }

        // --------------------------------------------------
        // SCRATCH BLOCK HANDLERS: TEXT PROCESSING
        // --------------------------------------------------

        tokenizeText(args) {
            return this.report(() => this.tokenize(args.TEXT));
        }

        createVocabulary(args) {
            return this.report(() => this.createVocabularyFromText(args.TEXT));
        }

        addToVocabulary(args) {
            return this.report(() => this.addTextToVocabulary(
                args.TEXT,
                this.parseJSON(args.VOCAB, "Vocabulary")
            ));
        }

        encodeText(args) {
            return this.report(() => this.encodeTextToIDs(
                args.TEXT,
                this.parseJSON(args.VOCAB, "Vocabulary")
            ));
        }

        decodeTokens(args) {
            return this.report(() => this.decodeIDsToText(
                this.parseJSON(args.TOKENS, "Token IDs"),
                this.parseJSON(args.VOCAB, "Vocabulary")
            ));
        }

        vocabularySize(args) {
            return this.report(() => {
                const vocabulary = this.parseJSON(args.VOCAB, "Vocabulary");
                this.validateVocabulary(vocabulary);
                return vocabulary.tokens.length;
            });
        }

        // --------------------------------------------------
        // SCRATCH BLOCK HANDLERS: EMBEDDINGS
        // --------------------------------------------------

        createEmbeddings(args) {
            return this.report(() => this.createEmbeddingTable(
                this.parseJSON(args.VOCAB, "Vocabulary"),
                Number(args.DIMENSIONS),
                Number(args.SEED)
            ));
        }

        extendEmbeddings(args) {
            return this.report(() => this.extendEmbeddingTable(
                this.parseJSON(args.EMBEDDINGS, "Embedding table"),
                this.parseJSON(args.VOCAB, "Vocabulary"),
                Number(args.SEED)
            ));
        }

        lookupEmbeddings(args) {
            return this.report(() => this.lookupEmbeddingVectors(
                this.parseJSON(args.TOKENS, "Token IDs"),
                this.parseJSON(args.EMBEDDINGS, "Embedding table")
            ));
        }

        averageEmbeddings(args) {
            return this.report(() => this.averageEmbeddingVectors(
                this.parseJSON(args.TOKENS, "Token IDs"),
                this.parseJSON(args.EMBEDDINGS, "Embedding table")
            ));
        }

        updateEmbeddings(args) {
            return this.report(() => this.updateEmbeddingTable(
                this.parseJSON(args.EMBEDDINGS, "Embedding table"),
                this.parseJSON(args.TOKENS, "Token IDs"),
                this.parseJSON(args.GRADIENTS, "Gradients"),
                Number(args.RATE)
            ));
        }
    }

    Scratch.extensions.register(new MyAI());
})(Scratch);

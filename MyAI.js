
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
                            X1: {type: Scratch.ArgumentType.NUMBER, defaultValue: 1},
                            X2: {type: Scratch.ArgumentType.NUMBER, defaultValue: 1},
                            W1: {type: Scratch.ArgumentType.NUMBER, defaultValue: 1},
                            W2: {type: Scratch.ArgumentType.NUMBER, defaultValue: 1},
                            BIAS: {type: Scratch.ArgumentType.NUMBER, defaultValue: 0}
                        }
                    },
                    {
                        opcode: "relu",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "ReLU [X]",
                        arguments: {X: {type: Scratch.ArgumentType.NUMBER, defaultValue: 0}}
                    },
                    {
                        opcode: "sigmoid",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "sigmoid [X]",
                        arguments: {X: {type: Scratch.ArgumentType.NUMBER, defaultValue: 0}}
                    },
                    {
                        opcode: "tanh",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "tanh [X]",
                        arguments: {X: {type: Scratch.ArgumentType.NUMBER, defaultValue: 0}}
                    },
                    {
                        opcode: "calculateLayer",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "calculate layer inputs [INPUTS] weights [WEIGHTS] biases [BIASES] activation [ACTIVATION]",
                        arguments: {
                            INPUTS: {type: Scratch.ArgumentType.STRING, defaultValue: "[1,2]"},
                            WEIGHTS: {type: Scratch.ArgumentType.STRING, defaultValue: "[[1,1]]"},
                            BIASES: {type: Scratch.ArgumentType.STRING, defaultValue: "[0]"},
                            ACTIVATION: {type: Scratch.ArgumentType.STRING, defaultValue: "relu"}
                        }
                    },
                    {
                        opcode: "calculateNetwork",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "calculate network inputs [INPUTS] layers [LAYERS]",
                        arguments: {
                            INPUTS: {type: Scratch.ArgumentType.STRING, defaultValue: "[1,2]"},
                            LAYERS: {type: Scratch.ArgumentType.STRING, defaultValue: "[]"}
                        }
                    },
                    {
                        opcode: "calculateMSE",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "calculate MSE target [TARGET] prediction [PREDICTION]",
                        arguments: {
                            TARGET: {type: Scratch.ArgumentType.STRING, defaultValue: "[1]"},
                            PREDICTION: {type: Scratch.ArgumentType.STRING, defaultValue: "[0]"}
                        }
                    },
                    {
                        opcode: "calculateMAE",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "calculate MAE target [TARGET] prediction [PREDICTION]",
                        arguments: {
                            TARGET: {type: Scratch.ArgumentType.STRING, defaultValue: "[1]"},
                            PREDICTION: {type: Scratch.ArgumentType.STRING, defaultValue: "[0]"}
                        }
                    },
                    {
                        opcode: "calculateMSEDerivative",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "calculate MSE derivative target [TARGET] prediction [PREDICTION]",
                        arguments: {
                            TARGET: {type: Scratch.ArgumentType.STRING, defaultValue: "[1]"},
                            PREDICTION: {type: Scratch.ArgumentType.STRING, defaultValue: "[0]"}
                        }
                    },
                    {
                        opcode: "calculateMAEDerivative",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "calculate MAE derivative target [TARGET] prediction [PREDICTION]",
                        arguments: {
                            TARGET: {type: Scratch.ArgumentType.STRING, defaultValue: "[1]"},
                            PREDICTION: {type: Scratch.ArgumentType.STRING, defaultValue: "[0]"}
                        }
                    },
                    {
                        opcode: "calculateBackpropagation",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "calculate backpropagation inputs [INPUTS] layers [LAYERS] target [TARGET]",
                        arguments: {
                            INPUTS: {type: Scratch.ArgumentType.STRING, defaultValue: "[1]"},
                            LAYERS: {type: Scratch.ArgumentType.STRING, defaultValue: "[]"},
                            TARGET: {type: Scratch.ArgumentType.STRING, defaultValue: "[1]"}
                        }
                    },
                    {
                        opcode: "trainNetwork",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "train network inputs [INPUTS] layers [LAYERS] target [TARGET] learning rate [RATE]",
                        arguments: {
                            INPUTS: {type: Scratch.ArgumentType.STRING, defaultValue: "[1]"},
                            LAYERS: {type: Scratch.ArgumentType.STRING, defaultValue: "[]"},
                            TARGET: {type: Scratch.ArgumentType.STRING, defaultValue: "[1]"},
                            RATE: {type: Scratch.ArgumentType.NUMBER, defaultValue: 0.01}
                        }
                    },
                    {
                        opcode: "trainDataset",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "train dataset layers [LAYERS] examples [EXAMPLES] epochs [EPOCHS] learning rate [RATE]",
                        arguments: {
                            LAYERS: {type: Scratch.ArgumentType.STRING, defaultValue: "[]"},
                            EXAMPLES: {
                                type: Scratch.ArgumentType.STRING,
                                defaultValue: '[{"inputs":[1],"target":[2]}]'
                            },
                            EPOCHS: {type: Scratch.ArgumentType.NUMBER, defaultValue: 10},
                            RATE: {type: Scratch.ArgumentType.NUMBER, defaultValue: 0.01}
                        }
                    },

                    // Text and vocabulary blocks from 0.6A.
                    {
                        opcode: "tokenizeText",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "tokenize text [TEXT]",
                        arguments: {
                            TEXT: {type: Scratch.ArgumentType.STRING, defaultValue: "Hello, how are you?"}
                        }
                    },
                    {
                        opcode: "createVocabulary",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "create vocabulary from text [TEXT]",
                        arguments: {
                            TEXT: {type: Scratch.ArgumentType.STRING, defaultValue: "Hello, how are you?"}
                        }
                    },
                    {
                        opcode: "addToVocabulary",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "add text [TEXT] to vocabulary [VOCAB]",
                        arguments: {
                            TEXT: {type: Scratch.ArgumentType.STRING, defaultValue: "I am learning."},
                            VOCAB: {
                                type: Scratch.ArgumentType.STRING,
                                defaultValue: '{"tokens":["<PAD>","<UNK>","<BOS>","<EOS>"]}'
                            }
                        }
                    },
                    {
                        opcode: "encodeText",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "encode text [TEXT] with vocabulary [VOCAB]",
                        arguments: {
                            TEXT: {type: Scratch.ArgumentType.STRING, defaultValue: "Hello, how are you?"},
                            VOCAB: {
                                type: Scratch.ArgumentType.STRING,
                                defaultValue: '{"tokens":["<PAD>","<UNK>","<BOS>","<EOS>","hello",",","how","are","you","?"]}'
                            }
                        }
                    },
                    {
                        opcode: "decodeTokens",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "decode tokens [TOKENS] with vocabulary [VOCAB]",
                        arguments: {
                            TOKENS: {type: Scratch.ArgumentType.STRING, defaultValue: "[2,4,5,6,7,8,9,3]"},
                            VOCAB: {
                                type: Scratch.ArgumentType.STRING,
                                defaultValue: '{"tokens":["<PAD>","<UNK>","<BOS>","<EOS>","hello",",","how","are","you","?"]}'
                            }
                        }
                    },
                    {
                        opcode: "vocabularySize",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "vocabulary size [VOCAB]",
                        arguments: {
                            VOCAB: {
                                type: Scratch.ArgumentType.STRING,
                                defaultValue: '{"tokens":["<PAD>","<UNK>","<BOS>","<EOS>"]}'
                            }
                        }
                    },

                    // Embedding blocks from 0.6B.
                    {
                        opcode: "createEmbeddings",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "create embeddings vocabulary [VOCAB] dimensions [DIMENSIONS] seed [SEED]",
                        arguments: {
                            VOCAB: {
                                type: Scratch.ArgumentType.STRING,
                                defaultValue: '{"tokens":["<PAD>","<UNK>","<BOS>","<EOS>","hello","world"]}'
                            },
                            DIMENSIONS: {type: Scratch.ArgumentType.NUMBER, defaultValue: 8},
                            SEED: {type: Scratch.ArgumentType.NUMBER, defaultValue: 12345}
                        }
                    },
                    {
                        opcode: "extendEmbeddings",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "extend embedding table [EMBEDDINGS] to vocabulary [VOCAB] seed [SEED]",
                        arguments: {
                            EMBEDDINGS: {
                                type: Scratch.ArgumentType.STRING,
                                defaultValue: '{"vocabularySize":6,"dimensions":2,"tokens":["<PAD>","<UNK>","<BOS>","<EOS>","hello","world"],"values":[[0,0],[0,0],[0,0],[0,0],[0.1,0.2],[0.3,0.4]]}'
                            },
                            VOCAB: {
                                type: Scratch.ArgumentType.STRING,
                                defaultValue: '{"tokens":["<PAD>","<UNK>","<BOS>","<EOS>","hello","world","new"]}'
                            },
                            SEED: {type: Scratch.ArgumentType.NUMBER, defaultValue: 12345}
                        }
                    },
                    {
                        opcode: "lookupEmbeddings",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "look up embeddings token IDs [TOKENS] table [EMBEDDINGS]",
                        arguments: {
                            TOKENS: {type: Scratch.ArgumentType.STRING, defaultValue: "[4,5]"},
                            EMBEDDINGS: {
                                type: Scratch.ArgumentType.STRING,
                                defaultValue: '{"vocabularySize":6,"dimensions":2,"tokens":["<PAD>","<UNK>","<BOS>","<EOS>","hello","world"],"values":[[0,0],[0,0],[0,0],[0,0],[0.1,0.2],[0.3,0.4]]}'
                            }
                        }
                    },
                    {
                        opcode: "averageEmbeddings",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "average embeddings token IDs [TOKENS] table [EMBEDDINGS]",
                        arguments: {
                            TOKENS: {type: Scratch.ArgumentType.STRING, defaultValue: "[4,5]"},
                            EMBEDDINGS: {
                                type: Scratch.ArgumentType.STRING,
                                defaultValue: '{"vocabularySize":6,"dimensions":2,"tokens":["<PAD>","<UNK>","<BOS>","<EOS>","hello","world"],"values":[[0,0],[0,0],[0,0],[0,0],[0.1,0.2],[0.3,0.4]]}'
                            }
                        }
                    },
                    {
                        opcode: "updateEmbeddings",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "update embedding table [EMBEDDINGS] token IDs [TOKENS] gradients [GRADIENTS] learning rate [RATE]",
                        arguments: {
                            EMBEDDINGS: {
                                type: Scratch.ArgumentType.STRING,
                                defaultValue: '{"vocabularySize":6,"dimensions":2,"tokens":["<PAD>","<UNK>","<BOS>","<EOS>","hello","world"],"values":[[0,0],[0,0],[0,0],[0,0],[0.1,0.2],[0.3,0.4]]}'
                            },
                            TOKENS: {type: Scratch.ArgumentType.STRING, defaultValue: "[4]"},
                            GRADIENTS: {type: Scratch.ArgumentType.STRING, defaultValue: "[[0.5,-0.5]]"},
                            RATE: {type: Scratch.ArgumentType.NUMBER, defaultValue: 0.1}
                        }
                    },

                    // Recurrent language-model blocks, upgraded to GRU in 0.7.
                    {
                        opcode: "createSequenceModel",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "create sequence model vocabulary [VOCAB] embeddings [EMBEDDINGS] hidden size [HIDDEN] seed [SEED]",
                        arguments: {
                            VOCAB: {
                                type: Scratch.ArgumentType.STRING,
                                defaultValue: '{"tokens":["<PAD>","<UNK>","<BOS>","<EOS>","hello","world"]}'
                            },
                            EMBEDDINGS: {type: Scratch.ArgumentType.STRING, defaultValue: "{}"},
                            HIDDEN: {type: Scratch.ArgumentType.NUMBER, defaultValue: 16},
                            SEED: {type: Scratch.ArgumentType.NUMBER, defaultValue: 12345}
                        }
                    },
                    {
                        opcode: "updateSequenceModel",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "update sequence model [MODEL] vocabulary [VOCAB] embeddings [EMBEDDINGS] seed [SEED]",
                        arguments: {
                            MODEL: {type: Scratch.ArgumentType.STRING, defaultValue: "{}"},
                            VOCAB: {
                                type: Scratch.ArgumentType.STRING,
                                defaultValue: '{"tokens":["<PAD>","<UNK>","<BOS>","<EOS>"]}'
                            },
                            EMBEDDINGS: {type: Scratch.ArgumentType.STRING, defaultValue: "{}"},
                            SEED: {type: Scratch.ArgumentType.NUMBER, defaultValue: 12345}
                        }
                    },
                    {
                        opcode: "trainSequenceModel",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "train sequence model [MODEL] vocabulary [VOCAB] dataset [DATASET] epochs [EPOCHS] learning rate [RATE] BPTT length [WINDOW]",
                        arguments: {
                            MODEL: {type: Scratch.ArgumentType.STRING, defaultValue: "{}"},
                            VOCAB: {type: Scratch.ArgumentType.STRING, defaultValue: '{"tokens":["<PAD>","<UNK>","<BOS>","<EOS>"]}'},
                            DATASET: {type: Scratch.ArgumentType.STRING, defaultValue: '[{"text":"hello gef"},{"text":"my name is gef"}]'},
                            EPOCHS: {type: Scratch.ArgumentType.NUMBER, defaultValue: 1},
                            RATE: {type: Scratch.ArgumentType.NUMBER, defaultValue: 0.01},
                            WINDOW: {type: Scratch.ArgumentType.NUMBER, defaultValue: 32}
                        }
                    },
                    {
                        opcode: "extractTrainedModel",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "extract trained model from result [RESULT]",
                        arguments: {
                            RESULT: {
                                type: Scratch.ArgumentType.STRING,
                                defaultValue: "{}"
                                }
                        }
                    },
                    {
                        opcode: "setSequenceModelName",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "set model [MODEL] name to [NAME]",
                        arguments: {
                            MODEL: {type: Scratch.ArgumentType.STRING, defaultValue: "{}"},
                            NAME: {type: Scratch.ArgumentType.STRING, defaultValue: "GEF"}
                        }
                    },
                    {
                        opcode: "sequenceModelName",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "model name [MODEL]",
                        arguments: {
                            MODEL: {type: Scratch.ArgumentType.STRING, defaultValue: "{}"}
                        }
                    },
                    {
                        opcode: "runSequence",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "run sequence token IDs [TOKENS] model [MODEL]",
                        arguments: {
                            TOKENS: {type: Scratch.ArgumentType.STRING, defaultValue: "[2,4]"},
                            MODEL: {type: Scratch.ArgumentType.STRING, defaultValue: "{}"}
                        }
                    },
                    {
                        opcode: "predictNextToken",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "predict next token after IDs [TOKENS] model [MODEL]",
                        arguments: {
                            TOKENS: {type: Scratch.ArgumentType.STRING, defaultValue: "[2,4]"},
                            MODEL: {type: Scratch.ArgumentType.STRING, defaultValue: "{}"}
                        }
                    },
                    // Text generation block, now backed by the GRU model.
                    {
                        opcode: "generateResponse",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "generate response to [PROMPT] model [MODEL] vocabulary [VOCAB] max tokens [MAX]",
                        arguments: {
                            PROMPT: {type: Scratch.ArgumentType.STRING, defaultValue: "user: what is an and gate? gef:"},
                            MODEL: {type: Scratch.ArgumentType.STRING, defaultValue: "{}"},
                            VOCAB: {
                                type: Scratch.ArgumentType.STRING,
                                defaultValue: '{"tokens":["<PAD>","<UNK>","<BOS>","<EOS>"]}'
                            },
                            MAX: {type: Scratch.ArgumentType.NUMBER, defaultValue: 50}
                        }
                    },
                    {
                        opcode: "getModelEmbeddings",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "get embeddings from model [MODEL]",
                        arguments: {
                            MODEL: {type: Scratch.ArgumentType.STRING, defaultValue: "{}"}
                        }
                    },
                    {
                        opcode: "sequenceModelInfo",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "sequence model information [MODEL]",
                        arguments: {
                            MODEL: {type: Scratch.ArgumentType.STRING, defaultValue: "{}"}
                        }
                    }
                ]
            };
        }

        // ==================================================
        // COMMON HELPERS
        // ==================================================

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
                return JSON.stringify({
                    error: error.message || "An unknown error occurred."
                });
            }
        }

        // Async version of report() for long jobs. It lets TurboWarp/the browser
        // process clicks and redraws while training continues.
        async reportAsync(callback) {
            try {
                return JSON.stringify(await callback());
            } catch (error) {
                return JSON.stringify({
                    error: error && error.message ? error.message : "An unknown error occurred."
                });
            }
        }

        // Pause briefly so the browser can update the page between training steps.
        yieldToBrowser() {
            return new Promise(resolve => setTimeout(resolve, 0));
        }

        // Repeatable random numbers make experiments reproducible.
        seededRandom(seed) {
            let state = Math.trunc(seed) >>> 0;

            return function () {
                state = (state + 0x6D2B79F5) >>> 0;
                let value = state;
                value = Math.imul(value ^ (value >>> 15), value | 1);
                value ^= value + Math.imul(value ^ (value >>> 7), value | 61);
                return ((value ^ (value >>> 14)) >>> 0) / 4294967296;
            };
        }

        // ==================================================
        // ACTIVATION FUNCTIONS AND DENSE NETWORK
        // ==================================================

        activate(value, activation) {
            switch (activation || "none") {
                case "relu":
                    return Math.max(0, value);

                case "sigmoid":
                    if (value >= 0) return 1 / (1 + Math.exp(-value));
                    const exp = Math.exp(value);
                    return exp / (1 + exp);

                case "tanh":
                    return Math.tanh(value);

                case "none":
                case "linear":
                    return value;

                default:
                    throw new Error("Unknown activation: " + activation);
            }
        }

        activationDerivative(z, output, activation) {
            switch (activation || "none") {
                case "relu":
                    return z > 0 ? 1 : 0;

                case "sigmoid":
                    return output * (1 - output);

                case "tanh":
                    return 1 - output * output;

                case "none":
                case "linear":
                    return 1;

                default:
                    throw new Error("Unknown activation: " + activation);
            }
        }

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

                if (!Array.isArray(layer.biases) ||
                    layer.biases.length !== layer.weights.length) {
                    throw new Error("Layer " + layerIndex +
                        " has an incorrect number of biases.");
                }

                const activation = layer.activation || "none";

                if (!["none", "linear", "relu", "sigmoid", "tanh"].includes(activation)) {
                    throw new Error("Unsupported activation: " + activation);
                }

                for (let neuron = 0; neuron < layer.weights.length; neuron++) {
                    const weights = layer.weights[neuron];

                    if (!Array.isArray(weights) || weights.length !== expectedInputs) {
                        throw new Error("Layer " + layerIndex +
                            " neuron " + neuron + " has the wrong number of weights.");
                    }

                    for (const weight of weights) {
                        if (typeof weight !== "number" || !Number.isFinite(weight)) {
                            throw new Error("Weights must be finite numbers.");
                        }
                    }

                    if (typeof layer.biases[neuron] !== "number" ||
                        !Number.isFinite(layer.biases[neuron])) {
                        throw new Error("Biases must be finite numbers.");
                    }
                }

                expectedInputs = layer.weights.length;
            }

            return true;
        }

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
                if (!Array.isArray(weights[neuron]) ||
                    weights[neuron].length !== inputs.length) {
                    throw new Error("The number of weights must match the inputs.");
                }

                let z = biases[neuron];

                for (let i = 0; i < inputs.length; i++) {
                    z += inputs[i] * weights[neuron][i];
                }

                outputs.push(this.activate(z, activation));
            }

            return outputs;
        }

        forward(inputs, layers) {
            this.numberArray(inputs, "Inputs");
            this.validateLayers(layers, inputs.length);

            let current = inputs.slice();

            for (const layer of layers) {
                current = this.layerForward(
                    current,
                    layer.weights,
                    layer.biases,
                    layer.activation || "none"
                );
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

                    for (let i = 0; i < current.length; i++) {
                        z += current[i] * layer.weights[neuron][i];
                    }

                    layerZ.push(z);
                    layerOutputs.push(this.activate(z, activation));
                }

                zValues.push(layerZ);
                activations.push(layerOutputs);
                current = layerOutputs;
            }

            return {predictions: current, activations, zValues};
        }

        // ==================================================
        // LOSS FUNCTIONS
        // ==================================================

        mse(target, prediction) {
            this.numberArray(target, "Target");
            this.numberArray(prediction, "Prediction");

            if (target.length !== prediction.length) {
                throw new Error("Target and prediction sizes must match.");
            }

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

            if (target.length !== prediction.length) {
                throw new Error("Target and prediction sizes must match.");
            }

            let total = 0;

            for (let i = 0; i < target.length; i++) {
                total += Math.abs(prediction[i] - target[i]);
            }

            return total / target.length;
        }

        mseDerivative(target, prediction) {
            this.numberArray(target, "Target");
            this.numberArray(prediction, "Prediction");

            if (target.length !== prediction.length) {
                throw new Error("Target and prediction sizes must match.");
            }

            return prediction.map((value, i) =>
                2 * (value - target[i]) / target.length
            );
        }

        maeDerivative(target, prediction) {
            this.numberArray(target, "Target");
            this.numberArray(prediction, "Prediction");

            if (target.length !== prediction.length) {
                throw new Error("Target and prediction sizes must match.");
            }

            return prediction.map((value, i) => {
                const difference = value - target[i];

                if (difference > 0) return 1 / target.length;
                if (difference < 0) return -1 / target.length;
                return 0;
            });
        }

        // ==================================================
        // BACKPROPAGATION
        // ==================================================

        backpropagation(inputs, layers, target) {
            this.numberArray(target, "Target");

            const cache = this.forwardWithCache(inputs, layers);
            const predictions = cache.predictions;

            if (target.length !== predictions.length) {
                throw new Error("Target size must match network output size.");
            }

            const layerCount = layers.length;
            const deltas = new Array(layerCount);
            const last = layerCount - 1;

            deltas[last] = [];

            const outputActivation = layers[last].activation || "none";

            for (let neuron = 0; neuron < predictions.length; neuron++) {
                const lossDerivative =
                    2 * (predictions[neuron] - target[neuron]) / predictions.length;

                const derivative = this.activationDerivative(
                    cache.zValues[last][neuron],
                    predictions[neuron],
                    outputActivation
                );

                deltas[last][neuron] = lossDerivative * derivative;
            }

            for (let layerIndex = last - 1; layerIndex >= 0; layerIndex--) {
                const layer = layers[layerIndex];
                const nextLayer = layers[layerIndex + 1];
                const activation = layer.activation || "none";

                deltas[layerIndex] = [];

                for (let neuron = 0; neuron < layer.weights.length; neuron++) {
                    let error = 0;

                    for (let nextNeuron = 0;
                        nextNeuron < nextLayer.weights.length;
                        nextNeuron++) {
                        error += nextLayer.weights[nextNeuron][neuron] *
                            deltas[layerIndex + 1][nextNeuron];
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

                for (let neuron = 0;
                    neuron < layers[layerIndex].weights.length;
                    neuron++) {
                    const neuronGradients = [];

                    for (let inputIndex = 0;
                        inputIndex < previousOutputs.length;
                        inputIndex++) {
                        neuronGradients.push(
                            deltas[layerIndex][neuron] * previousOutputs[inputIndex]
                        );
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

        // ==================================================
        // GRADIENT DESCENT AND DATASET TRAINING
        // ==================================================

        trainOne(inputs, layers, target, learningRate) {
            if (typeof learningRate !== "number" ||
                !Number.isFinite(learningRate) || learningRate < 0) {
                throw new Error("Learning rate must be a finite, nonnegative number.");
            }

            const result = this.backpropagation(inputs, layers, target);
            const updatedLayers = this.copyLayers(layers);

            for (let layerIndex = 0; layerIndex < updatedLayers.length; layerIndex++) {
                for (let neuron = 0;
                    neuron < updatedLayers[layerIndex].weights.length;
                    neuron++) {
                    for (let weightIndex = 0;
                        weightIndex < updatedLayers[layerIndex].weights[neuron].length;
                        weightIndex++) {
                        updatedLayers[layerIndex].weights[neuron][weightIndex] -=
                            learningRate *
                            result.weightGradients[layerIndex][neuron][weightIndex];
                    }

                    updatedLayers[layerIndex].biases[neuron] -=
                        learningRate * result.biasGradients[layerIndex][neuron];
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
                totalLoss += this.mse(
                    example.target,
                    this.forward(example.inputs, layers)
                );
            }

            return totalLoss / examples.length;
        }

        validateDataset(layers, examples) {
            if (!Array.isArray(examples) || examples.length === 0) {
                throw new Error("Examples must be a non-empty array.");
            }

            for (let i = 0; i < examples.length; i++) {
                const example = examples[i];

                if (!example || typeof example !== "object") {
                    throw new Error("Example " + i + " is invalid.");
                }

                this.numberArray(example.inputs, "Example " + i + " inputs");
                this.numberArray(example.target, "Example " + i + " target");

                if (this.forward(example.inputs, layers).length !== example.target.length) {
                    throw new Error("Example " + i +
                        " target size does not match the network output.");
                }
            }
        }

        trainOnDataset(layers, examples, epochs, learningRate) {
            if (!Number.isInteger(epochs) || epochs < 1 || epochs > 10000) {
                throw new Error("Epochs must be a whole number from 1 to 10000.");
            }

            if (typeof learningRate !== "number" ||
                !Number.isFinite(learningRate) || learningRate < 0) {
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
                    currentLayers = this.trainOne(
                        example.inputs,
                        currentLayers,
                        example.target,
                        learningRate
                    ).updatedLayers;
                }

                const epochLoss = this.evaluateDataset(currentLayers, examples);

                if (!Number.isFinite(epochLoss)) {
                    throw new Error("Training produced an invalid loss.");
                }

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

        // ==================================================
        // TEXT TOKENIZER AND VOCABULARY
        // ==================================================

        get specialTokens() {
            return ["<PAD>", "<UNK>", "<BOS>", "<EOS>"];
        }

        tokenize(text) {
            if (typeof text !== "string") {
                throw new Error("Text must be a string.");
            }

            const normalized = text.normalize("NFKC").toLowerCase();

            return normalized.match(
                /[\p{L}\p{N}]+(?:['’][\p{L}\p{N}]+)*|[^\s\p{L}\p{N}]/gu
            ) || [];
        }

        validateVocabulary(vocabulary) {
            if (!vocabulary || typeof vocabulary !== "object" ||
                !Array.isArray(vocabulary.tokens)) {
                throw new Error('Vocabulary must look like {"tokens":[...]} .');
            }

            const special = this.specialTokens;

            if (vocabulary.tokens.length < special.length) {
                throw new Error("Vocabulary is missing special tokens.");
            }

            for (let i = 0; i < special.length; i++) {
                if (vocabulary.tokens[i] !== special[i]) {
                    throw new Error("Vocabulary special tokens must occupy IDs 0 through 3.");
                }
            }

            const seen = new Set();

            for (const token of vocabulary.tokens) {
                if (typeof token !== "string" || token.length === 0) {
                    throw new Error("Vocabulary tokens must be non-empty strings.");
                }

                if (seen.has(token)) {
                    throw new Error("Vocabulary contains a duplicate token: " + token);
                }

                seen.add(token);
            }

            return true;
        }

        createVocabularyFromText(text) {
            const tokens = this.specialTokens.slice();
            const seen = new Set(tokens);

            for (const word of this.tokenize(text)) {
                if (!seen.has(word)) {
                    tokens.push(word);
                    seen.add(word);
                }
            }

            return {tokens};
        }

        addTextToVocabulary(text, vocabulary) {
            this.validateVocabulary(vocabulary);

            const tokens = vocabulary.tokens.slice();
            const seen = new Set(tokens);

            for (const word of this.tokenize(text)) {
                if (!seen.has(word)) {
                    tokens.push(word);
                    seen.add(word);
                }
            }

            return {tokens};
        }

        getTokenID(token, vocabulary) {
            const id = vocabulary.tokens.indexOf(token);
            return id === -1 ? 1 : id;
        }

        encodeTextToIDs(text, vocabulary) {
            this.validateVocabulary(vocabulary);

            const ids = [2];

            for (const token of this.tokenize(text)) {
                ids.push(this.getTokenID(token, vocabulary));
            }

            ids.push(3);
            return ids;
        }

        decodeIDsToText(ids, vocabulary) {
            this.validateVocabulary(vocabulary);

            if (!Array.isArray(ids)) {
                throw new Error("Token IDs must be an array.");
            }

            const output = [];

            for (const id of ids) {
                if (!Number.isInteger(id)) {
                    throw new Error("Every token ID must be a whole number.");
                }

                if (id < 0 || id >= vocabulary.tokens.length) {
                    throw new Error("Token ID " + id + " is outside the vocabulary.");
                }

                const token = vocabulary.tokens[id];

                if (token === "<PAD>" || token === "<BOS>") continue;
                if (token === "<EOS>") break;

                output.push(token);
            }

            return output.join(" ")
                .replace(/\s+([,.;:!?%])/gu, "$1")
                .replace(/([([{])\s+/gu, "$1")
                .replace(/\s+([)\]}])/gu, "$1");
        }

        // ==================================================
        // EMBEDDINGS
        // ==================================================

        validateEmbeddings(table) {
            if (!table || typeof table !== "object" ||
                !Array.isArray(table.values)) {
                throw new Error('Embedding table must contain a "values" array.');
            }

            if (!Number.isInteger(table.vocabularySize) || table.vocabularySize < 1) {
                throw new Error("Embedding vocabularySize must be a positive whole number.");
            }

            if (!Number.isInteger(table.dimensions) || table.dimensions < 1) {
                throw new Error("Embedding dimensions must be a positive whole number.");
            }

            if (!Array.isArray(table.tokens) ||
                table.tokens.length !== table.vocabularySize) {
                throw new Error("Embedding table must store one token name per row.");
            }

            if (table.values.length !== table.vocabularySize) {
                throw new Error("Embedding row count must equal vocabularySize.");
            }

            for (let i = 0; i < table.tokens.length; i++) {
                if (typeof table.tokens[i] !== "string" ||
                    table.tokens[i].length === 0) {
                    throw new Error("Embedding table token names must be non-empty strings.");
                }
            }

            for (let row = 0; row < table.values.length; row++) {
                if (!Array.isArray(table.values[row]) ||
                    table.values[row].length !== table.dimensions) {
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

        createEmbeddingTable(vocabulary, dimensions, seed) {
            this.validateVocabulary(vocabulary);

            if (!Number.isInteger(dimensions) || dimensions < 1 || dimensions > 256) {
                throw new Error("Embedding dimensions must be a whole number from 1 to 256.");
            }

            if (!Number.isFinite(seed)) {
                throw new Error("Seed must be a finite number.");
            }

            const vocabularySize = vocabulary.tokens.length;

            if (vocabularySize * dimensions > 2000000) {
                throw new Error("Embedding table is too large.");
            }

            const random = this.seededRandom(seed);
            const limit = Math.sqrt(3 / dimensions);
            const values = [];

            for (let token = 0; token < vocabularySize; token++) {
                const vector = [];

                for (let d = 0; d < dimensions; d++) {
                    vector.push(token === 0 ? 0 : (random() * 2 - 1) * limit);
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

            const expanded = this.createEmbeddingTable(
                vocabulary,
                table.dimensions,
                seed
            );

            for (let i = 0; i < table.vocabularySize; i++) {
                expanded.values[i] = table.values[i].slice();
            }

            return expanded;
        }

        lookupEmbeddingVectors(tokenIDs, table) {
            this.validateEmbeddings(table);

            if (!Array.isArray(tokenIDs) || tokenIDs.length === 0) {
                throw new Error("Token IDs must be a non-empty array.");
            }

            return tokenIDs.map(id => {
                if (!Number.isInteger(id)) {
                    throw new Error("Token IDs must be whole numbers.");
                }

                if (id < 0 || id >= table.vocabularySize) {
                    throw new Error("Token ID " + id + " is outside the embedding table.");
                }

                return table.values[id].slice();
            });
        }

        averageEmbeddingVectors(tokenIDs, table) {
            const vectors = this.lookupEmbeddingVectors(tokenIDs, table);
            const result = new Array(table.dimensions).fill(0);

            for (const vector of vectors) {
                for (let d = 0; d < table.dimensions; d++) {
                    result[d] += vector[d];
                }
            }

            for (let d = 0; d < result.length; d++) {
                result[d] /= vectors.length;
            }

            return result;
        }

        updateEmbeddingTable(table, tokenIDs, gradients, learningRate) {
            this.validateEmbeddings(table);

            if (!Array.isArray(tokenIDs) || tokenIDs.length === 0) {
                throw new Error("Token IDs must be a non-empty array.");
            }

            if (!Array.isArray(gradients) || gradients.length !== tokenIDs.length) {
                throw new Error("There must be one gradient vector per token ID.");
            }

            if (typeof learningRate !== "number" ||
                !Number.isFinite(learningRate) || learningRate < 0) {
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

                if (!Number.isInteger(id) || id < 0 ||
                    id >= table.vocabularySize) {
                    throw new Error("Token ID " + id + " is outside the embedding table.");
                }

                const gradient = gradients[i];

                if (!Array.isArray(gradient) ||
                    gradient.length !== table.dimensions) {
                    throw new Error("Gradient " + i + " has the wrong dimensions.");
                }

                for (let d = 0; d < table.dimensions; d++) {
                    if (typeof gradient[d] !== "number" ||
                        !Number.isFinite(gradient[d])) {
                        throw new Error("Gradient values must be finite numbers.");
                    }

                    // The padding token remains zero.
                    if (id !== 0) {
                        updated.values[id][d] -= learningRate * gradient[d];
                    }
                }
            }

            this.validateEmbeddings(updated);
            return updated;
        }

        // ==================================================
        // RECURRENT SEQUENCE MODEL (GRU)
        // ==================================================

        // Stable sigmoid used by the GRU gates.
        sigmoidValue(value) {
            if (value >= 0) {
                return 1 / (1 + Math.exp(-value));
            }

            const exp = Math.exp(value);
            return exp / (1 + exp);
        }

        // Validate the matrices shared by every GRU model.
        validateSequenceModel(model) {
            if (!model || model.type !== "myai-gru-v1" || model.modelVersion !== 2) {
                if (model && model.type === "myai-rnn-v1") {
                    throw new Error("This is an older RNN model. Run the update sequence model block once to convert it to a GRU before training or generating responses.");
                }
                throw new Error("This is not a supported My AI GRU sequence model.");
            }

            const V = model.vocabularySize;
            const E = model.embeddingDimensions;
            const H = model.hiddenSize;

            if (!Number.isInteger(V) || V < 4 ||
                !Number.isInteger(E) || E < 1 ||
                !Number.isInteger(H) || H < 1) {
                throw new Error("GRU model dimensions are invalid.");
            }

            if (!Array.isArray(model.tokens) || model.tokens.length !== V) {
                throw new Error("Model vocabulary size does not match its tokens.");
            }

            const checkMatrix = (matrix, rows, columns, name) => {
                if (!Array.isArray(matrix) || matrix.length !== rows) {
                    throw new Error(name + " has the wrong row count.");
                }

                for (const row of matrix) {
                    if (!Array.isArray(row) || row.length !== columns) {
                        throw new Error(name + " has the wrong column count.");
                    }

                    for (const value of row) {
                        if (typeof value !== "number" || !Number.isFinite(value)) {
                            throw new Error(name + " contains an invalid number.");
                        }
                    }
                }
            };

            const checkVector = (vector, length, name) => {
                if (!Array.isArray(vector) || vector.length !== length) {
                    throw new Error(name + " has the wrong length.");
                }

                for (const value of vector) {
                    if (typeof value !== "number" || !Number.isFinite(value)) {
                        throw new Error(name + " contains an invalid number.");
                    }
                }
            };

            checkMatrix(model.embeddings, V, E, "Embeddings");
            checkMatrix(model.updateInputWeights, H, E, "Update-gate input weights");
            checkMatrix(model.updateRecurrentWeights, H, H, "Update-gate recurrent weights");
            checkVector(model.updateBiases, H, "Update-gate biases");
            checkMatrix(model.resetInputWeights, H, E, "Reset-gate input weights");
            checkMatrix(model.resetRecurrentWeights, H, H, "Reset-gate recurrent weights");
            checkVector(model.resetBiases, H, "Reset-gate biases");
            checkMatrix(model.candidateInputWeights, H, E, "Candidate input weights");
            checkMatrix(model.candidateRecurrentWeights, H, H, "Candidate recurrent weights");
            checkVector(model.candidateBiases, H, "Candidate biases");
            checkMatrix(model.outputWeights, V, H, "Output weights");
            checkVector(model.outputBiases, V, "Output biases");

            for (let i = 0; i < model.tokens.length; i++) {
                if (typeof model.tokens[i] !== "string" || model.tokens[i].length === 0) {
                    throw new Error("Model contains an invalid vocabulary token at ID " + i + ".");
                }
            }

            return true;
        }

        // A checked validator for the previous vanilla-RNN format.
        // It is used only by the one-time RNN-to-GRU conversion path.
        validateLegacyRNNModel(model) {
            if (!model || model.type !== "myai-rnn-v1") {
                throw new Error("The model is neither a supported GRU nor a legacy RNN.");
            }

            const V = model.vocabularySize;
            const E = model.embeddingDimensions;
            const H = model.hiddenSize;

            if (!Number.isInteger(V) || V < 4 ||
                !Number.isInteger(E) || E < 1 ||
                !Number.isInteger(H) || H < 1) {
                throw new Error("Legacy RNN model dimensions are invalid.");
            }

            const checkMatrix = (matrix, rows, columns, name) => {
                if (!Array.isArray(matrix) || matrix.length !== rows) {
                    throw new Error(name + " has the wrong row count.");
                }
                for (const row of matrix) {
                    if (!Array.isArray(row) || row.length !== columns ||
                        row.some(value => typeof value !== "number" || !Number.isFinite(value))) {
                        throw new Error(name + " contains an invalid row.");
                    }
                }
            };

            if (!Array.isArray(model.tokens) || model.tokens.length !== V) {
                throw new Error("Legacy RNN token list is invalid.");
            }

            checkMatrix(model.embeddings, V, E, "Legacy embeddings");
            checkMatrix(model.inputWeights, H, E, "Legacy input weights");
            checkMatrix(model.recurrentWeights, H, H, "Legacy recurrent weights");
            checkMatrix(model.outputWeights, V, H, "Legacy output weights");

            if (!Array.isArray(model.hiddenBiases) || model.hiddenBiases.length !== H ||
                model.hiddenBiases.some(value => typeof value !== "number" || !Number.isFinite(value))) {
                throw new Error("Legacy hidden biases are invalid.");
            }

            if (!Array.isArray(model.outputBiases) || model.outputBiases.length !== V ||
                model.outputBiases.some(value => typeof value !== "number" || !Number.isFinite(value))) {
                throw new Error("Legacy output biases are invalid.");
            }

            return true;
        }

        // Performs one GRU recurrence.
        // z decides how much old memory to keep; r controls how much old memory
        // is considered when constructing the candidate state.
        gruForwardStep(embedding, previousHidden, model) {
            const H = model.hiddenSize;
            const E = model.embeddingDimensions;
            const update = new Array(H);
            const reset = new Array(H);
            const candidate = new Array(H);
            const hidden = new Array(H);
            const resetHidden = new Array(H);

            for (let h = 0; h < H; h++) {
                let updateValue = model.updateBiases[h];
                let resetValue = model.resetBiases[h];

                for (let e = 0; e < E; e++) {
                    updateValue += model.updateInputWeights[h][e] * embedding[e];
                    resetValue += model.resetInputWeights[h][e] * embedding[e];
                }

                for (let j = 0; j < H; j++) {
                    updateValue += model.updateRecurrentWeights[h][j] * previousHidden[j];
                    resetValue += model.resetRecurrentWeights[h][j] * previousHidden[j];
                }

                update[h] = this.sigmoidValue(updateValue);
                reset[h] = this.sigmoidValue(resetValue);
                resetHidden[h] = reset[h] * previousHidden[h];
            }

            for (let h = 0; h < H; h++) {
                let candidateValue = model.candidateBiases[h];

                for (let e = 0; e < E; e++) {
                    candidateValue += model.candidateInputWeights[h][e] * embedding[e];
                }

                for (let j = 0; j < H; j++) {
                    candidateValue += model.candidateRecurrentWeights[h][j] * resetHidden[j];
                }

                candidate[h] = Math.tanh(candidateValue);
                hidden[h] = update[h] * previousHidden[h] +
                    (1 - update[h]) * candidate[h];
            }

            return {hidden, update, reset, candidate, resetHidden};
        }

        // Creates a GRU from the supplied vocabulary and embedding table.
        initializeSequenceModel(vocabulary, embeddingTable, hiddenSize, seed) {
            this.validateVocabulary(vocabulary);
            this.validateEmbeddings(embeddingTable);

            if (embeddingTable.vocabularySize !== vocabulary.tokens.length) {
                throw new Error("Vocabulary and embedding table sizes do not match.");
            }

            for (let i = 0; i < vocabulary.tokens.length; i++) {
                if (embeddingTable.tokens[i] !== vocabulary.tokens[i]) {
                    throw new Error("Vocabulary and embedding token order do not match.");
                }
            }

            if (!Number.isInteger(hiddenSize) || hiddenSize < 1 || hiddenSize > 256) {
                throw new Error("Hidden size must be a whole number from 1 to 256.");
            }

            if (!Number.isFinite(seed)) {
                throw new Error("Seed must be a finite number.");
            }

            const V = vocabulary.tokens.length;
            const E = embeddingTable.dimensions;
            const H = hiddenSize;

            if (V * H + 3 * H * H + 3 * H * E > 2000000) {
                throw new Error("GRU model is too large for this browser project.");
            }

            const random = this.seededRandom(seed);
            const inputLimit = Math.sqrt(1 / E);
            const recurrentLimit = Math.sqrt(1 / H);
            const outputLimit = Math.sqrt(1 / H);

            const makeMatrix = (rows, columns, limit) => {
                const matrix = [];
                for (let r = 0; r < rows; r++) {
                    const row = [];
                    for (let c = 0; c < columns; c++) {
                        row.push((random() * 2 - 1) * limit);
                    }
                    matrix.push(row);
                }
                return matrix;
            };

            const model = {
                type: "myai-gru-v1",
                modelVersion: 2,
                cellType: "GRU",
                identity: {name: "GEF"},
                vocabularySize: V,
                embeddingDimensions: E,
                hiddenSize: H,
                tokens: vocabulary.tokens.slice(),
                embeddings: embeddingTable.values.map(row => row.slice()),

                updateInputWeights: makeMatrix(H, E, inputLimit),
                updateRecurrentWeights: makeMatrix(H, H, recurrentLimit),
                updateBiases: new Array(H).fill(0),

                resetInputWeights: makeMatrix(H, E, inputLimit),
                resetRecurrentWeights: makeMatrix(H, H, recurrentLimit),
                resetBiases: new Array(H).fill(0),

                candidateInputWeights: makeMatrix(H, E, inputLimit),
                candidateRecurrentWeights: makeMatrix(H, H, recurrentLimit),
                candidateBiases: new Array(H).fill(0),

                outputWeights: makeMatrix(V, H, outputLimit),
                outputBiases: new Array(V).fill(0)
            };

            model.embeddings[0] = new Array(E).fill(0);
            this.validateSequenceModel(model);
            return model;
        }

        // Upgrades a legacy vanilla RNN or synchronizes an existing GRU after
        // vocabulary growth. Existing learned embeddings/output rows are retained.
        synchronizeSequenceModel(model, vocabulary, embeddingTable, seed) {
            this.validateVocabulary(vocabulary);
            this.validateEmbeddings(embeddingTable);

            if (!Number.isFinite(seed)) {
                throw new Error("Seed must be a finite number.");
            }

            let baseModel;
            let wasLegacyRNN = false;

            if (model && model.type === "myai-rnn-v1") {
                this.validateLegacyRNNModel(model);
                wasLegacyRNN = true;

                const H = model.hiddenSize;
                const E = model.embeddingDimensions;
                const zeroMatrix = (rows, columns) =>
                    Array.from({length: rows}, () => new Array(columns).fill(0));

                // The legacy RNN's input/recurrent weights become the GRU's
                // candidate branch. z≈0 and r≈1 initially reproduce its behavior.
                baseModel = {
                    type: "myai-gru-v1",
                    modelVersion: 2,
                    cellType: "GRU",
                    identity: model.identity && typeof model.identity === "object"
                        ? JSON.parse(JSON.stringify(model.identity))
                        : {name: "GEF"},
                    vocabularySize: model.vocabularySize,
                    embeddingDimensions: E,
                    hiddenSize: H,
                    tokens: model.tokens.slice(),
                    embeddings: model.embeddings.map(row => row.slice()),

                    updateInputWeights: zeroMatrix(H, E),
                    updateRecurrentWeights: zeroMatrix(H, H),
                    updateBiases: new Array(H).fill(-5),

                    resetInputWeights: zeroMatrix(H, E),
                    resetRecurrentWeights: zeroMatrix(H, H),
                    resetBiases: new Array(H).fill(5),

                    candidateInputWeights: model.inputWeights.map(row => row.slice()),
                    candidateRecurrentWeights: model.recurrentWeights.map(row => row.slice()),
                    candidateBiases: model.hiddenBiases.slice(),

                    outputWeights: model.outputWeights.map(row => row.slice()),
                    outputBiases: model.outputBiases.slice()
                };
            } else {
                this.validateSequenceModel(model);
                baseModel = JSON.parse(JSON.stringify(model));
            }

            const oldVocabularySize = baseModel.vocabularySize;
            const newVocabularySize = vocabulary.tokens.length;
            const H = baseModel.hiddenSize;
            const E = baseModel.embeddingDimensions;

            if (newVocabularySize < oldVocabularySize) {
                throw new Error("The new vocabulary cannot be shorter than the existing model vocabulary.");
            }

            for (let i = 0; i < oldVocabularySize; i++) {
                if (vocabulary.tokens[i] !== baseModel.tokens[i]) {
                    throw new Error("Vocabulary order changed. Existing model token IDs must not be rearranged.");
                }
            }

            if (embeddingTable.vocabularySize !== newVocabularySize) {
                throw new Error("Vocabulary and embedding table sizes do not match.");
            }

            for (let i = 0; i < newVocabularySize; i++) {
                if (embeddingTable.tokens[i] !== vocabulary.tokens[i]) {
                    throw new Error("Vocabulary and embedding token order do not match.");
                }
            }

            if (embeddingTable.dimensions !== E) {
                throw new Error("Embedding dimensions cannot change while updating an existing model.");
            }

            if (newVocabularySize * H + 3 * H * H + 3 * H * E > 2000000) {
                throw new Error("Updated GRU model is too large for this browser project.");
            }

            // Keep learned vectors for existing IDs; take only newly appended
            // token vectors from the external embedding table.
            const synchronizedEmbeddings = [];
            for (let i = 0; i < newVocabularySize; i++) {
                synchronizedEmbeddings.push(
                    i < oldVocabularySize
                        ? baseModel.embeddings[i].slice()
                        : embeddingTable.values[i].slice()
                );
            }
            synchronizedEmbeddings[0] = new Array(E).fill(0);

            const outputWeights = baseModel.outputWeights.map(row => row.slice());
            const outputBiases = baseModel.outputBiases.slice();
            const addedTokens = newVocabularySize - oldVocabularySize;

            if (addedTokens > 0) {
                // Skip the seeded draws for the six GRU matrices so appended
                // output rows are stable and repeatable across vocabulary batches.
                const random = this.seededRandom(seed);
                const valuesToSkip = 3 * H * E + 3 * H * H + oldVocabularySize * H;
                for (let i = 0; i < valuesToSkip; i++) random();

                const outputLimit = Math.sqrt(1 / H);
                for (let token = 0; token < addedTokens; token++) {
                    const row = new Array(H);
                    for (let h = 0; h < H; h++) {
                        row[h] = (random() * 2 - 1) * outputLimit;
                    }
                    outputWeights.push(row);
                    outputBiases.push(0);
                }
            }

            const updatedModel = {
                ...baseModel,
                type: "myai-gru-v1",
                modelVersion: 2,
                cellType: "GRU",
                vocabularySize: newVocabularySize,
                tokens: vocabulary.tokens.slice(),
                embeddings: synchronizedEmbeddings,
                outputWeights,
                outputBiases
            };

            this.validateSequenceModel(updatedModel);

            if (wasLegacyRNN) {
                console.log("GEF model upgraded: vanilla RNN → GRU.");
                console.log("Existing embeddings, output weights, and output biases were retained.");
                console.log("RNN candidate weights were reused; GRU gates were initialized to approximate the old RNN.");
            }

            return updatedModel;
        }

        // Converts output scores into probabilities.
        // PAD and BOS are blocked because they should not be generated as words.
        softmaxLanguage(logits) {
            if (!Array.isArray(logits) || logits.length < 4) {
                throw new Error("The model needs at least four vocabulary tokens.");
            }

            const allowed = [];
            let maximum = -Infinity;

            for (let i = 0; i < logits.length; i++) {
                if (i === 0 || i === 2) continue;

                if (!Number.isFinite(logits[i])) {
                    throw new Error("Model generated an invalid output score.");
                }

                allowed.push(i);
                if (logits[i] > maximum) maximum = logits[i];
            }

            const probabilities = new Array(logits.length).fill(0);
            let total = 0;

            for (const id of allowed) {
                const value = Math.exp(logits[id] - maximum);
                probabilities[id] = value;
                total += value;
            }

            if (!Number.isFinite(total) || total <= 0) {
                throw new Error("Could not calculate output probabilities.");
            }

            for (const id of allowed) {
                probabilities[id] /= total;
            }

            return probabilities;
        }

        // Converts a training dataset into token-ID sequences.
        // Each item may be a raw ID array, {tokens:[...]}, or {text:"..."}.
        prepareSequenceDataset(dataset, vocabulary, model) {
            this.validateVocabulary(vocabulary);

            if (!Array.isArray(dataset) || dataset.length === 0) {
                throw new Error("Dataset must be a non-empty array of training examples.");
            }

            if (vocabulary.tokens.length !== model.vocabularySize) {
                throw new Error("The training vocabulary size does not match the model. Update the model first.");
            }

            for (let i = 0; i < vocabulary.tokens.length; i++) {
                if (vocabulary.tokens[i] !== model.tokens[i]) {
                    throw new Error("Training vocabulary order does not match the model token IDs.");
                }
            }

            const sequences = [];

            for (let sampleIndex = 0; sampleIndex < dataset.length; sampleIndex++) {
                const sample = dataset[sampleIndex];
                let tokenIDs;

                if (Array.isArray(sample)) {
                    tokenIDs = sample.slice();
                } else if (sample && typeof sample === "object") {
                    if (Array.isArray(sample.tokens)) {
                        tokenIDs = sample.tokens.slice();
                    } else if (typeof sample.text === "string") {
                        tokenIDs = this.encodeTextToIDs(sample.text, vocabulary);
                    } else {
                        throw new Error("Dataset example " + sampleIndex + " needs a tokens array or text string.");
                    }
                } else {
                    throw new Error("Dataset example " + sampleIndex + " is invalid.");
                }

                if (tokenIDs.length < 2) {
                    throw new Error("Dataset example " + sampleIndex + " needs at least two tokens.");
                }

                if (tokenIDs.length > 512) {
                    throw new Error("Dataset example " + sampleIndex + " is longer than the 512-token limit.");
                }

                for (let i = 0; i < tokenIDs.length; i++) {
                    const id = tokenIDs[i];

                    if (!Number.isInteger(id) || id < 0 || id >= model.vocabularySize) {
                        throw new Error("Dataset example " + sampleIndex + " contains an invalid token ID at position " + i + ".");
                    }

                    // PAD and BOS are masked by the language-model softmax, so they
                    // cannot be used as targets. Normal encoded text starts with BOS
                    // and ends with EOS, which is supported.
                    if (i > 0 && (id === 0 || id === 2)) {
                        throw new Error("PAD and BOS cannot be target tokens. Do not pad training sequences; encode each text separately.");
                    }
                }

                sequences.push(tokenIDs);
            }

            return sequences;
        }

        // Calculates cross-entropy for one sequence without changing the model.
        evaluateSequenceExample(tokenIDs, model) {
            const H = model.hiddenSize;
            let hidden = new Array(H).fill(0);
            let totalLoss = 0;
            const count = tokenIDs.length - 1;

            for (let t = 0; t < count; t++) {
                const embedding = model.embeddings[tokenIDs[t]];
                const step = this.gruForwardStep(embedding, hidden, model);
                hidden = step.hidden;

                const logits = new Array(model.vocabularySize);
                for (let token = 0; token < model.vocabularySize; token++) {
                    let score = model.outputBiases[token];
                    for (let h = 0; h < H; h++) {
                        score += model.outputWeights[token][h] * hidden[h];
                    }
                    logits[token] = score;
                }

                const probabilities = this.softmaxLanguage(logits);
                const targetID = tokenIDs[t + 1];
                totalLoss -= Math.log(Math.max(probabilities[targetID], 1e-12));
            }

            return totalLoss / count;
        }

        // Trains one sequence with truncated backpropagation through time (BPTT).
        trainSequenceExample(model, tokenIDs, learningRate, bpttLength) {
            const V = model.vocabularySize;
            const E = model.embeddingDimensions;
            const H = model.hiddenSize;
            const timeSteps = tokenIDs.length - 1;
            const zeroHidden = new Array(H).fill(0);
            const hiddenStates = new Array(timeSteps);
            const stepCaches = new Array(timeSteps);
            let hidden = zeroHidden.slice();

            // Forward pass: cache the gates required by the GRU derivatives.
            for (let t = 0; t < timeSteps; t++) {
                const embedding = model.embeddings[tokenIDs[t]];
                const cache = this.gruForwardStep(embedding, hidden, model);
                hidden = cache.hidden;
                hiddenStates[t] = hidden.slice();
                stepCaches[t] = cache;
            }

            const updateInputGradients = Array.from({length: H}, () => new Array(E).fill(0));
            const updateRecurrentGradients = Array.from({length: H}, () => new Array(H).fill(0));
            const updateBiasGradients = new Array(H).fill(0);

            const resetInputGradients = Array.from({length: H}, () => new Array(E).fill(0));
            const resetRecurrentGradients = Array.from({length: H}, () => new Array(H).fill(0));
            const resetBiasGradients = new Array(H).fill(0);

            const candidateInputGradients = Array.from({length: H}, () => new Array(E).fill(0));
            const candidateRecurrentGradients = Array.from({length: H}, () => new Array(H).fill(0));
            const candidateBiasGradients = new Array(H).fill(0);

            const outputGradients = Array.from({length: V}, () => new Array(H).fill(0));
            const outputBiasGradients = new Array(V).fill(0);
            const embeddingGradients = new Map();
            let totalLoss = 0;

            // Each BPTT window is differentiated independently. The hidden state
            // itself is passed forward, but gradients stop at each window boundary.
            for (let windowEnd = timeSteps; windowEnd > 0;) {
                const windowStart = Math.max(0, windowEnd - bpttLength);
                let futureHiddenGradient = new Array(H).fill(0);

                for (let t = windowEnd - 1; t >= windowStart; t--) {
                    const cache = stepCaches[t];
                    const hiddenState = hiddenStates[t];
                    const previousHidden = t === 0 ? zeroHidden : hiddenStates[t - 1];
                    const embedding = model.embeddings[tokenIDs[t]];
                    const targetID = tokenIDs[t + 1];
                    const logits = new Array(V);

                    for (let token = 0; token < V; token++) {
                        let score = model.outputBiases[token];
                        for (let h = 0; h < H; h++) {
                            score += model.outputWeights[token][h] * hiddenState[h];
                        }
                        logits[token] = score;
                    }

                    const probabilities = this.softmaxLanguage(logits);
                    totalLoss -= Math.log(Math.max(probabilities[targetID], 1e-12));

                    // Derivative from this time step's output softmax.
                    const hiddenGradient = futureHiddenGradient.slice();

                    for (let token = 0; token < V; token++) {
                        const outputDelta = probabilities[token] -
                            (token === targetID ? 1 : 0);
                        outputBiasGradients[token] += outputDelta;

                        for (let h = 0; h < H; h++) {
                            outputGradients[token][h] += outputDelta * hiddenState[h];
                            hiddenGradient[h] += model.outputWeights[token][h] * outputDelta;
                        }
                    }

                    // h = z * h_previous + (1-z) * candidate
                    const updatePreDelta = new Array(H);
                    const resetPreDelta = new Array(H);
                    const candidatePreDelta = new Array(H);
                    const previousHiddenGradient = new Array(H).fill(0);
                    const candidateResetGradient = new Array(H).fill(0);

                    for (let h = 0; h < H; h++) {
                        const z = cache.update[h];
                        const r = cache.reset[h];
                        const n = cache.candidate[h];
                        const dh = hiddenGradient[h];

                        const dUpdate = dh * (previousHidden[h] - n);
                        updatePreDelta[h] = dUpdate * z * (1 - z);

                        const dCandidate = dh * (1 - z);
                        candidatePreDelta[h] = dCandidate * (1 - n * n);
                    }

                    // Backpropagate through the candidate's recurrent matrix:
                    // candidate uses reset_gate * previous_hidden.
                    for (let j = 0; j < H; j++) {
                        let gradient = 0;
                        for (let h = 0; h < H; h++) {
                            gradient += model.candidateRecurrentWeights[h][j] *
                                candidatePreDelta[h];
                        }
                        candidateResetGradient[j] = gradient;
                    }

                    // First compute every reset-gate derivative. This must be a
                    // separate pass because each recurrent sum below uses all H
                    // resetPreDelta entries.
                    for (let j = 0; j < H; j++) {
                        const r = cache.reset[j];
                        const dReset = candidateResetGradient[j] * previousHidden[j];
                        resetPreDelta[j] = dReset * r * (1 - r);
                    }

                    // Now accumulate all recurrent contributions to h_previous.
                    for (let j = 0; j < H; j++) {
                        const r = cache.reset[j];
                        previousHiddenGradient[j] += hiddenGradient[j] * cache.update[j];

                        for (let h = 0; h < H; h++) {
                            previousHiddenGradient[j] +=
                                model.updateRecurrentWeights[h][j] * updatePreDelta[h];
                            previousHiddenGradient[j] +=
                                model.resetRecurrentWeights[h][j] * resetPreDelta[h];
                        }

                        previousHiddenGradient[j] += candidateResetGradient[j] * r;
                    }

                    // Accumulate parameter gradients for all three gates.
                    for (let h = 0; h < H; h++) {
                        updateBiasGradients[h] += updatePreDelta[h];
                        resetBiasGradients[h] += resetPreDelta[h];
                        candidateBiasGradients[h] += candidatePreDelta[h];

                        for (let e = 0; e < E; e++) {
                            updateInputGradients[h][e] += updatePreDelta[h] * embedding[e];
                            resetInputGradients[h][e] += resetPreDelta[h] * embedding[e];
                            candidateInputGradients[h][e] += candidatePreDelta[h] * embedding[e];
                        }

                        for (let j = 0; j < H; j++) {
                            updateRecurrentGradients[h][j] +=
                                updatePreDelta[h] * previousHidden[j];
                            resetRecurrentGradients[h][j] +=
                                resetPreDelta[h] * previousHidden[j];
                            candidateRecurrentGradients[h][j] +=
                                candidatePreDelta[h] * cache.resetHidden[j];
                        }
                    }

                    // The embedding receives gradients from update, reset, and candidate gates.
                    const inputTokenID = tokenIDs[t];
                    if (inputTokenID !== 0) {
                        if (!embeddingGradients.has(inputTokenID)) {
                            embeddingGradients.set(inputTokenID, new Array(E).fill(0));
                        }

                        const rowGradient = embeddingGradients.get(inputTokenID);

                        for (let e = 0; e < E; e++) {
                            let gradient = 0;
                            for (let h = 0; h < H; h++) {
                                gradient += model.updateInputWeights[h][e] * updatePreDelta[h];
                                gradient += model.resetInputWeights[h][e] * resetPreDelta[h];
                                gradient += model.candidateInputWeights[h][e] * candidatePreDelta[h];
                            }
                            rowGradient[e] += gradient;
                        }
                    }

                    futureHiddenGradient = previousHiddenGradient;
                }

                windowEnd = windowStart;
            }

            // Average gradients and clip them before applying updates.
            const scale = 1 / timeSteps;
            const clip = value => Math.max(-5, Math.min(5, value * scale));

            const updateGateParameters = (inputWeights, recurrentWeights, biases,
                inputGradients, recurrentGradients, biasGradients) => {
                for (let h = 0; h < H; h++) {
                    biases[h] -= learningRate * clip(biasGradients[h]);
                    for (let e = 0; e < E; e++) {
                        inputWeights[h][e] -= learningRate * clip(inputGradients[h][e]);
                    }
                    for (let j = 0; j < H; j++) {
                        recurrentWeights[h][j] -= learningRate * clip(recurrentGradients[h][j]);
                    }
                }
            };

            updateGateParameters(
                model.updateInputWeights, model.updateRecurrentWeights, model.updateBiases,
                updateInputGradients, updateRecurrentGradients, updateBiasGradients
            );
            updateGateParameters(
                model.resetInputWeights, model.resetRecurrentWeights, model.resetBiases,
                resetInputGradients, resetRecurrentGradients, resetBiasGradients
            );
            updateGateParameters(
                model.candidateInputWeights, model.candidateRecurrentWeights, model.candidateBiases,
                candidateInputGradients, candidateRecurrentGradients, candidateBiasGradients
            );

            for (let token = 0; token < V; token++) {
                model.outputBiases[token] -= learningRate * clip(outputBiasGradients[token]);
                for (let h = 0; h < H; h++) {
                    model.outputWeights[token][h] -=
                        learningRate * clip(outputGradients[token][h]);
                }
            }

            for (const [tokenID, gradient] of embeddingGradients.entries()) {
                for (let e = 0; e < E; e++) {
                    model.embeddings[tokenID][e] -= learningRate * clip(gradient[e]);
                }
            }

            model.embeddings[0] = new Array(E).fill(0);
            this.validateSequenceModel(model);

            return {
                loss: totalLoss / timeSteps,
                predictedTokens: timeSteps,
                updatedParameters: true
            };
        }

        // Trains a complete dataset over multiple epochs without locking the UI.
        async trainLanguageModel(model, vocabulary, dataset, epochs, learningRate, bpttLength) {
            this.validateSequenceModel(model);

            if (!Number.isInteger(epochs) || epochs < 1 || epochs > 10000) {
                throw new Error("Epochs must be a whole number from 1 to 10000.");
            }

            if (typeof learningRate !== "number" ||
                !Number.isFinite(learningRate) || learningRate <= 0 || learningRate > 1) {
                throw new Error("Learning rate must be greater than 0 and no more than 1.");
            }

            if (!Number.isInteger(bpttLength) || bpttLength < 1 || bpttLength > 512) {
                throw new Error("BPTT length must be a whole number from 1 to 512.");
            }

            const sequences = this.prepareSequenceDataset(dataset, vocabulary, model);
            let totalTrainingTokens = 0;
            for (const sequence of sequences) totalTrainingTokens += sequence.length - 1;

            const estimatedOperations = totalTrainingTokens * epochs *
                (model.vocabularySize * model.hiddenSize +
                    3 * model.hiddenSize * (model.embeddingDimensions + model.hiddenSize));

            // This is an estimate for the console only, not a hard training cutoff.
            // Training now yields between examples so large jobs do not monopolize
            // the browser's main thread for the entire run.
            console.log("Estimated training operations:", estimatedOperations);

            const trainedModel = JSON.parse(JSON.stringify(model));
            if (!trainedModel.identity || typeof trainedModel.identity !== "object") {
                trainedModel.identity = {name: "GEF"};
            } else if (typeof trainedModel.identity.name !== "string") {
                trainedModel.identity.name = "GEF";
            }

            let initialLossTotal = 0;
            for (const sequence of sequences) {
                initialLossTotal += this.evaluateSequenceExample(sequence, trainedModel);
                await this.yieldToBrowser();
            }
            const initialLoss = initialLossTotal / sequences.length;

            // Full-dataset evaluation is expensive with a large vocabulary.
            // Measure it every five epochs, plus the final epoch, instead of
            // repeating a complete evaluation after every training epoch.
            const evaluationInterval = 5;
            const lossHistory = [];
            const lossEpochs = [];
            const updateLossHistory = [];
            let tokensTrained = 0;

            console.log("========== GEF GRU TRAINING START ==========");
            console.log("Model:", trainedModel.identity.name);
            console.log("GRU hidden size:", trainedModel.hiddenSize);
            console.log("Vocabulary size:", trainedModel.vocabularySize);
            console.log("Training examples:", sequences.length);
            console.log("Initial evaluated loss:", initialLoss);

            const logInterval = Math.max(1, Math.floor(epochs / 20));

            for (let epoch = 0; epoch < epochs; epoch++) {
                let updateLoss = 0;

                for (const sequence of sequences) {
                    const result = this.trainSequenceExample(
                        trainedModel, sequence, learningRate, bpttLength
                    );
                    updateLoss += result.loss;
                    tokensTrained += result.predictedTokens;
                    await this.yieldToBrowser();
                }

                updateLoss /= sequences.length;
                updateLossHistory.push(updateLoss);

                if (!Number.isFinite(updateLoss)) {
                    throw new Error("Training produced an invalid update loss.");
                }

                // Evaluate only at the configured interval. Always evaluate the
                // final epoch too, so finalLoss reflects the finished model even
                // when the requested epoch count is not a multiple of five.
                const shouldEvaluate =
                    (epoch + 1) % evaluationInterval === 0 || epoch === epochs - 1;
                let evaluatedLoss = null;

                if (shouldEvaluate) {
                    let evaluatedLossTotal = 0;
                    for (const sequence of sequences) {
                        evaluatedLossTotal += this.evaluateSequenceExample(sequence, trainedModel);
                        await this.yieldToBrowser();
                    }
                    evaluatedLoss = evaluatedLossTotal / sequences.length;

                    if (!Number.isFinite(evaluatedLoss)) {
                        throw new Error("Training produced an invalid evaluated loss.");
                    }

                    lossHistory.push(evaluatedLoss);
                    lossEpochs.push(epoch + 1);
                }

                if ((epoch + 1) % logInterval === 0 || epoch === 0 || epoch === epochs - 1) {
                    console.log(
                        "GEF GRU epoch " + (epoch + 1) + "/" + epochs,
                        "| evaluated loss:", shouldEvaluate ? evaluatedLoss : "skipped (evaluated every " + evaluationInterval + " epochs)",
                        "| update loss:", updateLoss
                    );
                }
            }

            this.validateSequenceModel(trainedModel);
            const finalLoss = lossHistory[lossHistory.length - 1];

            console.log("========== GEF GRU TRAINING COMPLETE ==========");
            console.log("Initial evaluated loss:", initialLoss);
            console.log("Final evaluated loss:", finalLoss);
            console.log("Loss change:", finalLoss - initialLoss);

            return {
                trainedModel,
                modelName: trainedModel.identity.name,
                epochs,
                learningRate,
                bpttLength,
                examplesTrained: sequences.length * epochs,
                tokensTrained,
                initialLoss,
                finalLoss,
                evaluationInterval,
                lossHistory,
                lossEpochs,
                updateLossHistory
            };
        }

        // Sets or changes the model's stored identity without changing its weights.
        setLanguageModelName(model, name) {
            this.validateSequenceModel(model);

            if (typeof name !== "string" || name.trim().length === 0) {
                throw new Error("The model name must be a non-empty string.");
            }

            const updated = JSON.parse(JSON.stringify(model));
            updated.identity = {name: name.trim()};
            return updated;
        }

        // Reads the name stored inside the model.
        getLanguageModelName(model) {
            this.validateSequenceModel(model);
            return model.identity && typeof model.identity.name === "string"
                ? model.identity.name
                : "Unnamed model";
        }

        // Processes input tokens in order through the GRU gates.
        runSequenceForward(tokenIDs, model) {
            this.validateSequenceModel(model);

            if (!Array.isArray(tokenIDs) || tokenIDs.length === 0) {
                throw new Error("Token IDs must be a non-empty array.");
            }

            if (tokenIDs.length > 512) {
                throw new Error("A sequence may contain at most 512 tokens in this version.");
            }

            if (tokenIDs.length * model.vocabularySize > 500000) {
                throw new Error("This sequence would produce too many token probabilities. Shorten the sequence or vocabulary.");
            }

            const H = model.hiddenSize;
            let hidden = new Array(H).fill(0);
            const hiddenStates = [];
            const probabilities = [];
            const predictedTokenIDs = [];

            for (let position = 0; position < tokenIDs.length; position++) {
                const tokenID = tokenIDs[position];

                if (!Number.isInteger(tokenID) || tokenID < 0 ||
                    tokenID >= model.vocabularySize) {
                    throw new Error("Token ID at position " + position + " is outside the model vocabulary.");
                }

                hidden = this.gruForwardStep(
                    model.embeddings[tokenID],
                    hidden,
                    model
                ).hidden;

                hiddenStates.push(hidden.slice());
                const logits = new Array(model.vocabularySize);

                for (let token = 0; token < model.vocabularySize; token++) {
                    let score = model.outputBiases[token];
                    for (let h = 0; h < H; h++) {
                        score += model.outputWeights[token][h] * hidden[h];
                    }
                    logits[token] = score;
                }

                const tokenProbabilities = this.softmaxLanguage(logits);
                probabilities.push(tokenProbabilities);

                let bestID = 1;
                let bestProbability = -1;
                for (let token = 0; token < tokenProbabilities.length; token++) {
                    if (tokenProbabilities[token] > bestProbability) {
                        bestProbability = tokenProbabilities[token];
                        bestID = token;
                    }
                }
                predictedTokenIDs.push(bestID);
            }

            return {hiddenStates, probabilities, predictedTokenIDs};
        }

        // Returns the next-token prediction after all supplied tokens.
        predictNext(tokenIDs, model) {
            const result = this.runSequenceForward(tokenIDs, model);

            const probabilities =
                result.probabilities[result.probabilities.length - 1];

            const tokenID =
                result.predictedTokenIDs[result.predictedTokenIDs.length - 1];

            return {
                tokenID,
                token: model.tokens[tokenID],
                probability: probabilities[tokenID],
                probabilities
            };
        }

        
        // Generates a reply one token at a time using the GRU recurrence.
        generateLanguageResponse(prompt, model, vocabulary, maxTokens) {
            this.validateSequenceModel(model);
            this.validateVocabulary(vocabulary);

            if (typeof prompt !== "string") {
                throw new Error("The prompt must be text.");
            }

            if (vocabulary.tokens.length !== model.vocabularySize ||
                vocabulary.tokens.some((token, index) => token !== model.tokens[index])) {
                throw new Error("The supplied vocabulary does not match the model.");
            }

            if (!Number.isInteger(maxTokens) || maxTokens < 1 || maxTokens > 512) {
                throw new Error("Maximum tokens must be from 1 to 512.");
            }

            console.log("========== GEF GRU GENERATION START ==========");
            console.log("GEF original prompt:", prompt);

            const promptIDs = this.encodeTextToIDs(prompt, vocabulary);
            if (promptIDs[promptIDs.length - 1] === 3) promptIDs.pop();

            console.log("GEF prompt tokens:", promptIDs.map((tokenID, position) => ({
                position,
                tokenID,
                token: vocabulary.tokens[tokenID]
            })));

            const H = model.hiddenSize;
            let hidden = new Array(H).fill(0);
            console.log("GEF initial GRU hidden state:", hidden.slice());

            // Process the entire prompt before predicting the first response token.
            for (let promptIndex = 0; promptIndex < promptIDs.length; promptIndex++) {
                const tokenID = promptIDs[promptIndex];
                const previousHidden = hidden.slice();
                const cache = this.gruForwardStep(
                    model.embeddings[tokenID], hidden, model
                );
                hidden = cache.hidden;

                let stateChange = 0;
                for (let h = 0; h < H; h++) {
                    stateChange += Math.abs(hidden[h] - previousHidden[h]);
                }

                console.log("GEF GRU prompt processing:", {
                    position: promptIndex,
                    tokenID,
                    token: vocabulary.tokens[tokenID],
                    updateGate: cache.update.map(value => Number(value.toFixed(4))),
                    resetGate: cache.reset.map(value => Number(value.toFixed(4))),
                    hiddenState: hidden.slice(),
                    totalStateChange: stateChange
                });
            }

            console.log("GEF final prompt hidden state:", hidden.slice());
            console.log("GEF saturated neurons:",
                hidden.filter(value => Math.abs(value) > 0.95).length, "/", H);

            const generatedTokenIDs = [];
            const repetitionCounts = new Map();
            let stoppedByEOS = false;
            let stoppedByRepetitionGuard = false;

            for (let step = 0; step < maxTokens; step++) {
                const logits = new Array(model.vocabularySize);

                for (let tokenID = 0; tokenID < model.vocabularySize; tokenID++) {
                    let score = model.outputBiases[tokenID];
                    for (let h = 0; h < H; h++) {
                        score += model.outputWeights[tokenID][h] * hidden[h];
                    }
                    logits[tokenID] = score;
                }

                for (const [tokenID, count] of repetitionCounts.entries()) {
                    if (tokenID !== 3) logits[tokenID] -= 2.5 + (count - 1) * 1.5;
                }

                const generatedLength = generatedTokenIDs.length;
                const previousToken = generatedLength > 0
                    ? generatedTokenIDs[generatedLength - 1] : -1;
                const precedingToken = generatedLength > 1
                    ? generatedTokenIDs[generatedLength - 2] : -1;

                for (let tokenID = 0; tokenID < logits.length; tokenID++) {
                    if (tokenID === 0 || tokenID === 2) continue;

                    if (tokenID === previousToken) {
                        logits[tokenID] -= 1000000;
                        continue;
                    }

                    if (generatedLength >= 2) {
                        let repeatsTrigram = false;
                        for (let i = 0; i <= generatedLength - 3; i++) {
                            if (generatedTokenIDs[i] === precedingToken &&
                                generatedTokenIDs[i + 1] === previousToken &&
                                generatedTokenIDs[i + 2] === tokenID) {
                                repeatsTrigram = true;
                                break;
                            }
                        }
                        if (repeatsTrigram) logits[tokenID] -= 1000000;
                    }
                }

                const probabilities = this.softmaxLanguage(logits);
                const rankedTokens = probabilities
                    .map((probability, tokenID) => ({
                        token: vocabulary.tokens[tokenID],
                        tokenID,
                        probability
                    }))
                    .sort((a, b) => b.probability - a.probability)
                    .slice(0, 5);

                console.log("GEF GRU predictions at step " + step + ":", rankedTokens);

                let bestTokenID = -1;
                let bestProbability = -1;

                for (let tokenID = 0; tokenID < probabilities.length; tokenID++) {
                    if (tokenID === 0 || tokenID === 2) continue;
                    if (Number.isFinite(probabilities[tokenID]) &&
                        probabilities[tokenID] > bestProbability) {
                        bestProbability = probabilities[tokenID];
                        bestTokenID = tokenID;
                    }
                }

                if (bestTokenID === -1) {
                    throw new Error("Could not select a valid next token.");
                }

                console.log("GEF selected token:", vocabulary.tokens[bestTokenID],
                    "ID:", bestTokenID, "probability:", bestProbability);

                if (bestTokenID === 3) {
                    stoppedByEOS = true;
                    console.log("GEF stopped because it generated EOS.");
                    break;
                }

                generatedTokenIDs.push(bestTokenID);
                repetitionCounts.set(bestTokenID,
                    (repetitionCounts.get(bestTokenID) || 0) + 1);

                if (generatedTokenIDs.length >= 6) {
                    const tail = generatedTokenIDs.slice(-6);
                    if (tail.every(id => id === tail[0])) {
                        generatedTokenIDs.splice(-6);
                        stoppedByRepetitionGuard = true;
                        console.warn("GEF repetition guard stopped generation.");
                        break;
                    }
                }

                // Feed the generated token through the GRU, not the old RNN path.
                hidden = this.gruForwardStep(
                    model.embeddings[bestTokenID], hidden, model
                ).hidden;
            }

            const text = this.decodeIDsToText(generatedTokenIDs, vocabulary);
            console.log("========== GEF GRU GENERATION COMPLETE ==========");
            console.log("GEF response:", text);
            console.log("GEF generated token IDs:", generatedTokenIDs);
            console.log("GEF stopped by EOS:", stoppedByEOS);
            console.log("GEF stopped by repetition guard:", stoppedByRepetitionGuard);

            return {
                text,
                tokenIDs: generatedTokenIDs,
                generatedTokenCount: generatedTokenIDs.length,
                stoppedByEOS,
                stoppedByRepetitionGuard
            };
        }


        // Extracts the model's current embeddings into the 0.6B table format.
        extractModelEmbeddings(model) {
            this.validateSequenceModel(model);

            return {
                vocabularySize: model.vocabularySize,
                dimensions: model.embeddingDimensions,
                tokens: model.tokens.slice(),
                values: model.embeddings.map(row => row.slice())
            };
        }

        // Returns model dimensions so we can inspect the architecture.
        getSequenceModelInfo(model) {
            this.validateSequenceModel(model);

            return {
                type: model.type,
                modelVersion: model.modelVersion,
                cellType: "GRU",
                name: model.identity && typeof model.identity.name === "string" ? model.identity.name : "Unnamed model",
                vocabularySize: model.vocabularySize,
                embeddingDimensions: model.embeddingDimensions,
                hiddenSize: model.hiddenSize,
                updateInputWeightShape: [model.hiddenSize, model.embeddingDimensions],
                updateRecurrentWeightShape: [model.hiddenSize, model.hiddenSize],
                resetInputWeightShape: [model.hiddenSize, model.embeddingDimensions],
                resetRecurrentWeightShape: [model.hiddenSize, model.hiddenSize],
                candidateInputWeightShape: [model.hiddenSize, model.embeddingDimensions],
                candidateRecurrentWeightShape: [model.hiddenSize, model.hiddenSize],
                outputWeightShape: [model.vocabularySize, model.hiddenSize]
            };
        }

        // ==================================================
        // SCRATCH BLOCK HANDLERS: ORIGINAL NETWORK
        // ==================================================

        calculateNeuron(args) {
            return Number(args.X1) * Number(args.W1) +
                Number(args.X2) * Number(args.W2) +
                Number(args.BIAS);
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

        // ==================================================
        // SCRATCH BLOCK HANDLERS: TEXT AND VOCABULARY
        // ==================================================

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

        // ==================================================
        // SCRATCH BLOCK HANDLERS: EMBEDDINGS
        // ==================================================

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

        // ==================================================
        // SCRATCH BLOCK HANDLERS: SEQUENCE MODEL
        // ==================================================

        createSequenceModel(args) {
            return this.report(() => this.initializeSequenceModel(
                this.parseJSON(args.VOCAB, "Vocabulary"),
                this.parseJSON(args.EMBEDDINGS, "Embedding table"),
                Number(args.HIDDEN),
                Number(args.SEED)
            ));
        }

        updateSequenceModel(args) {
            return this.report(() => this.synchronizeSequenceModel(
                this.parseJSON(args.MODEL, "Sequence model"),
                this.parseJSON(args.VOCAB, "Vocabulary"),
                this.parseJSON(args.EMBEDDINGS, "Embedding table"),
                Number(args.SEED)
            ));
        }

        trainSequenceModel(args) {
            return this.reportAsync(() => this.trainLanguageModel(
                this.parseJSON(args.MODEL, "Sequence model"),
                this.parseJSON(args.VOCAB, "Vocabulary"),
                this.parseJSON(args.DATASET, "Training dataset"),
                Number(args.EPOCHS),
                Number(args.RATE),
                Number(args.WINDOW)
            ));
        }

        setSequenceModelName(args) {
            return this.report(() => this.setLanguageModelName(
                this.parseJSON(args.MODEL, "Sequence model"),
                args.NAME
            ));
        }

        sequenceModelName(args) {
            return this.report(() => this.getLanguageModelName(
                this.parseJSON(args.MODEL, "Sequence model")
            ));
        }

        runSequence(args) {
            return this.report(() => this.runSequenceForward(
                this.parseJSON(args.TOKENS, "Token IDs"),
                this.parseJSON(args.MODEL, "Sequence model")
            ));
        }

        predictNextToken(args) {
            return this.report(() => this.predictNext(
                this.parseJSON(args.TOKENS, "Token IDs"),
                this.parseJSON(args.MODEL, "Sequence model")
            ));
        }

        // Returns plain text so TurboWarp can display it directly in a say block.
        generateResponse(args) {
            try {
                const result = this.generateLanguageResponse(
                    args.PROMPT,
                    this.parseJSON(args.MODEL, "Sequence model"),
                    this.parseJSON(args.VOCAB, "Vocabulary"),
                    Number(args.MAX)
                );

                return result.text;
            } catch (error) {
                return "[GEF error] " + (error.message || "An unknown error occurred.");
            }
        }

        getModelEmbeddings(args) {
            return this.report(() => this.extractModelEmbeddings(
                this.parseJSON(args.MODEL, "Sequence model")
            ));
        }

        sequenceModelInfo(args) {
            return this.report(() => this.getSequenceModelInfo(
                this.parseJSON(args.MODEL, "Sequence model")
            ));
        }

        extractTrainedModel(args) {
            return this.report(() => {
                const result = this.parseJSON(
                    args.RESULT,
                    "Training result"
                );

                if (!result || !result.trainedModel) {
                    throw new Error("Training result does not contain a trained model.");
                }

                this.validateSequenceModel(result.trainedModel);

                return result.trainedModel;
            });
        }
    }

    Scratch.extensions.register(new MyAI());
})(Scratch);

## Part2: Neural Nets
In this part, you will be using the PyTorch and NumPy libraries to implement neural net. The PyTorch library will do most of the heavy lifting for you, but it is still up to you to implement the right high-level instructions to train the model.

The basic neural network model consists of a sequence of hidden layers sandwiched by an input and output layer. Input is fed into it from the input layer and the data is passed through the hidden layers and out to the output layer. Induced by every neural network is a function $F_{W}$ which is given by propagating the data through the layers.

To make things more precise, in lecture you learned of a function $f_{w}(x)=\sum_{i=1}^{n} w_{i} x_{i}+b$ . In this assignment, given weight matrices $W_{1}$ , $W_{2}$ with $W_{1} \in R^{h ×d}$ , $W_{2} \in R^{h ×2}$ and bias vectors $b_{1} \in R^{h}$ and $b_{2} \in R^{2}$ , you will learn a function $F_{W}$ defined as

$$F_{W}(x)=W_{2}\sigma (W_{1}x+b_{1})+b_{2}$$

where σ is your activation function. In part 2, you should use either of the sigmoid or ReLU activation functions. You will use 32 hidden units $(h=32)$ and 3072 input units, one for each channel of each pixel in an image $(d=(32)^{2}(3)=3072)$.

### Datasets
The dataset consists of 10000 32x32 colored images (a subset of the CIFAR-10 dataset, provided by Alex Krizhevsky), split for you into 7500 training examples (of which 2999 are negative and 4501 are positive) and 2500 development examples.

The data set is included within the coding template. When you uncompress this you'll find a binary object that our reader code will unpack for you.

### Training and Development
- **Training**: To train the neural network you are going to need to minimize the empirical risk R(W)R(W) which is defined as the mean loss determined by some loss function. For this assignment you can use cross entropy for that loss function. In the case of binary classification, the empirical risk is given by $$\mathcal{R}(W)=\frac{1}{n} \sum_{i=1}^{n} y_{i} \log \hat{y}_{i}+\left(1-y_{i}\right) \log \left(1-\hat{y}_{i}\right)$$
where $y_i$ are the labels and $\hat{y}_{i}$ are determined by $\hat{y}_{i}=\sigma(F_{W}(x_{i}))$ where $\sigma(x)=\frac{1}{1+e^{-x}}$ is the sigmoid function. For this assignment, you won't have to implement these functions yourself; you can use the built-in PyTorch functions.
Notice that because PyTorch's **CrossEntropyLoss** incorporates a sigmoid function, you do not need to explicitly include an activation function in the last layer of your network.
- **Development**: After you have trained your neural network model, you will have your model decide whether or not images in the development set contain animals in them. This is done by evaluating your network $F_{W}$ on each example in the development set, and then taking the index of the maximum of the two outputs (argmax).
- **Data Standardization**: Convergence speed and accuracies can be improved greatly by simply centralizing your input data by subtracting the sample mean and dividing by the sample standard deviation. More precisely, you can alter your data matrix X by simply setting $X:=(X-\mu) / \sigma$.

With the aforementioned model design and tips, you should expect around 0.84 dev-set accuracy.

### Extra credit: CIFAR-100 superclasses
For an extra 10% worth of the points on this MP, your task will be to pick any two superclasses from the CIFAR-100 dataset (described in the same place as CIFAR-10) and rework your neural net from part 2, if necessary, to distinguish between those two superclasses. A superclass contains 2500 training images and 500 testing images, so between two superclasses you will be working with 3/5 the amount of data in total (6000 total images here versus 10000 total in the main MP).

To begin working on the extra credit, we recommend that you make a copy of the entire directory containing your solution to the second part of the main MP. Then replace the data directory and the file reader.py, and modify your file neuralnet.py, as described in the next two paragraphs.
- Replace CIFAR-10 with CIFAR-100, and download the new reader

You can download the CIFAR-100 data here and extract it to the same place where you've placed the data for the main MP. A custom reader for it is provided here; to use it with the CIFAR-100 data, you should rename this to reader.py and replace the existing file of that name in your working directory.
-  Modify neuralnet.py in order to choose the two CIFAR-100 classes you want to classify

Define two global variables class1 and class2 at the top level of the file neuralnet.py (that is, outside of the NeuralNet class). Set the values of these variables to integers, in order to choose the two classes that you want to classify for extra credit. The order of the superclasses listed on the CIFAR description page hints at the index for each superclass; for example, "aquatic mammals" is 0 and "vehicles 2" is 19.

- Now that you have the new classification task, the first thing you should do is to try running the same code that you used in part 2 of the regular MP, to re-train your neural net on these new data, then test it to see how well it performs. This can be your baseline; your goal for extra credit will be to find new algorithms that give you better accuracy. Your new algorithm can be anything you like (a network with more layers, or with more nodes per hidden layer, or a convolutional neural network, or any other algorithm of your choice). Note that your revised neural net must still have fewer than 500,000 total parameters.

## Provided Code Skeleton
We have provided skeleton.zip with the descriptions below. For Part 1, do not import any nonstandard libraries except pygame (pygame version 1.9.4) and numpy.


### Part 2
- `reader.py` - This file is responsible for reading in the data set. It creates a giant NumPy array of feature vectors corresponding to each image.

- `mp5_part2.py` - This is the main file that starts the program, and computes the accuracy, precision, recall, and F1-score using your implementation

- `neuralnet.py` is file where you will be doing all of your work for part 2. You are given a NeuralNet class which implements a torch.nn/module. This class consists of `__init__()`, `forward()`, and `step()` functions. (Beyond the important details below, more on what each of these methods in the NeuralNet class should do is given in the skeleton code.)

    - `__init__()` is where you will need to construct the network architecture. There are multiple ways to do this.

        - One way is to use the Linear and Sequential objects. Keep in mind that Linear uses a Kaiming He uniform initialization to initialize the weight matrices and sets the bias terms to all zeros.

        - Another way you could do things is by explicitly defining weight matrices $W_1$, $W_2$, … and bias terms $b_1$, $b_2$, … by defining them as Tensors. This approach is more hands on and will allow you to choose your own initialization. For this assignment, however, Kaiming He uniform initialization should suffice and should be a good choice.
        
        Additionally, you can initialize an optimizer object in this function to use to optimize your network in the step() function.

    - `forward()` should perform a forward pass through your network. This means it should explicitly evaluate $F_W(x)$ . This can be done by simply calling your Sequential object defined in `__init__()` or (if you opted to define tensors explicitly) by multiplying through the weight matrices with your data.   

    - `step()` should perform one iteration of training. This means it should perform one gradient update through one batch of training data (not the entire set of training data). You can do this by either calling `loss_fn(yhat, y).backward()` then updating the weights directly yourself, or you can use an optimizer object that you may have initialized in `__init__()` to help you update the network. Be sure to call zero_grad() on your optimizer in order to clear the gradient buffer. When you return the loss_value from this function, make sure you return `loss_value.item()` (which works if it is just a single number) or `loss_value.detach().cpu().numpy()` (which separates the loss value from the computations that led up to it, moves it to the CPU—important if you decide to work locally on a GPU, bearing in mind that Gradescope won't be configured with a GPU—and then converts it to a NumPy array). This allows proper garbage collection to take place (lest your program possibly exceed the memory limits fixed on Gradescope).

    - `fit()` takes as input the training data, training labels, development set, and the maximum number of iterations. The training data provided is the output from reader.py. The training labels is a Tensor consisting of labels corresponding to each image in the training data. The development set is the Tensor of images that you are going to test your implementation on. The maximum number of iterations is the number you specified with `--max_iter` (it is 500 by default)`.fit()` outputs the predicted labels. It should construct a NeuralNet object, and iteratively call the neural net's `step()` to train the network. This should be done by feeding in batches of data determined by batch size. You will use a batch size of 100 for this assignment. max_iter is the number of batches (not the number of epochs!) in your training process.

- `mp5_data` is the file of data set. See reader.py and mp5_part2.py for how to load and process the data.

To learn more about how to run the MP, run `python3 mp5_part2.py -h` in your terminal.

You should definitely use the PyTorch documentation, linked multiple times on this page, to help you with implementation details. You can also use this PyTorch Tutorial as a reference to help you with your implementation. There are also other guides out there such as this one.
## Deliverables
This MP will be submitted via Bb. Please upload only the following files to Bb.


- `neuralnet.py` for part 2.
- report.pdf

## Report Checklist

### Part 2

1. Report the Average Classification Rate, Precision, Recall, and F1-score for your implementation.
2. Add a graph that plots epochs vs losses at that epoch.
3. Describe any trends that you see. Is this expected or surprising? What do you think is the explanation for the observations?
4. Report Extra Credit section, if any.

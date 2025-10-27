# Age Prediction from Face Images

This project implements a computer vision model to predict a person's age from their facial photograph using deep learning techniques.

## Project Overview

The project uses a dataset of 7,591 facial images with corresponding age labels to train a deep learning model for age prediction. The model is built using TensorFlow/Keras and implements image processing techniques for accurate age estimation.

## Dataset Details

- Total images: 7,591
- Age range: 1-100 years
- Data distribution: Majority of subjects (approximately 3,800) are between 20-40 years old
- Data format: Images in the `/datasets/faces/final_files/` directory with corresponding labels in `labels.csv`

## Technical Implementation

### Dependencies

- TensorFlow
- Keras
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Pillow (PIL)

### Model Architecture

The model uses a sequential architecture with:
- Dense layers for feature extraction
- ReLU activation for hidden layers
- Linear activation for the output layer (for continuous age prediction)
- Mean Squared Error (MSE) loss function
- Stochastic Gradient Descent (SGD) optimizer

### Data Preprocessing

- Images are rescaled to [0,1] range
- Data augmentation techniques implemented:
  - Random rotation (up to 20 degrees)
  - Width/height shifts (up to 20%)
  - Shearing transformations
  - Zoom range adjustments
  - Horizontal flips
- Images are resized to 256x256 pixels
- Dataset split: 75% training, 25% validation

## Results

The model achieved:
- Final training MAE (Mean Absolute Error): 3.18 years
- Final validation MAE: 7.65 years
- Best validation MAE: 6.64 years (achieved at epoch 17)

## Project Structure

```
Computer-Vision/
├── Computer_Vision.ipynb     # Main notebook with model implementation
├── README.md                 # Project documentation
└── run_model_on_gpu.py      # Script for GPU training
```

## Usage

1. Open `Computer_Vision.ipynb` in Jupyter Notebook or VS Code
2. Install required dependencies
3. Run cells sequentially to:
   - Load and preprocess the data
   - Perform exploratory data analysis
   - Train the model
   - Evaluate results

For GPU training, use the generated `run_model_on_gpu.py` script.
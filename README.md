Diffusion framework that jointly synthesizes high-resolution remote sensing images and land use maps, addressing the need for multimodal spatial representation
Instructions provided in README markdown file
This repository is based on [ControlNet](https://github.com/lllyasviel/ControlNet), which provided the foundation for our implementation.It focuses on using satellite imagery and land use pattern data to train a model with unique Geo Loss and Consistency Loss components. The goal is to generate images that are highly consistent with both geographical and structural features. This tool is designed for the automated processing and generation of large-scale satellite imagery.
For the training process, the output for consistency loss will come with other losses
see image provided (Geo Loss png)
The Geo Loss is written in -ldm-models-diffusion
Trained with A100 GPU and for experiment steps GPU with vram larger than 24GB is also recommended.
Preparation
Before you begin, please ensure you have completed the following steps:
1. Python Environment and Library Installation
This project requires a specific set of libraries to run. Use the following command to install all the necessary dependencies at once:
pip install gradio==3.16.2 \
    albumentations==1.3.0 \
    opencv-contrib-python \
    osmnx==1.3.0 \
    imageio==2.9.0 \
    imageio-ffmpeg==0.4.2 \
    pytorch-lightning==1.5.0 \
    omegaconf==2.1.1 \
    test-tube>=0.7.5 \
    streamlit==1.12.1 \
    einops \
    transformers \
    webdataset==0.2.5 \
    kornia==0.6 \
    open_clip_torch==2.0.2 \
    invisible-watermark>=0.1.5 \
    streamlit-drawable-canvas==0.8.0 \
    torchmetrics==0.6.0 \
    timm==1.0.15 \
    addict==2.4.0 \
    yapf==0.32.0 \
    prettytable==3.6.0 \
    safetensors \
    basicsr==1.4.2 \
    cmake \
    lit
2. Model and Data File Setup
Please ensure your project folder structure matches the relative paths defined in the scripts. 
Additionally, since this project involves geospatial data, you will need api key from mapbox and a safe link and environment for OpenStreetMap
Here is the file structure with explanations:

dualcontrolnet3d/
‚îú‚îÄ‚îÄ **annotator/**:
‚îÇ   ‚îî‚îÄ‚îÄ Contains code for annotating data.
‚îú‚îÄ‚îÄ **cldm/**:
‚îÇ   ‚îî‚îÄ‚îÄ Contains code and files related to "Conditional Latent Diffusion Models."
‚îú‚îÄ‚îÄ **evaluate/**:
‚îÇ   ‚îî‚îÄ‚îÄ A folder dedicated to evaluating the model's performance.related to tables
‚îÇ   ‚îú‚îÄ‚îÄ **evaluate1.py**: A script for the first part of the evaluation process.
‚îÇ   ‚îú‚îÄ‚îÄ **evaluate2.py**: A script for the second part of the evaluation process.
‚îÇ   ‚îî‚îÄ‚îÄ **evaluate3.py**: A script for the third part of the evaluation process.
‚îú‚îÄ‚îÄ **ldm/**:
‚îÇ   ‚îî‚îÄ‚îÄ Contains code and files for "Latent Diffusion Models" and includes the `Geo Loss` file.
‚îú‚îÄ‚îÄ **models/**:
‚îÇ   ‚îî‚îÄ‚îÄ A folder to store pre-trained or trained model files.
‚îÇ
‚îú‚îÄ‚îÄ **Geo Loss**:
‚îÇ   ‚îî‚îÄ‚îÄ A PNG image, a visualization the training logs for geospatial loss function used in the model.
‚îú‚îÄ‚îÄ **README.md**:
‚îÇ   ‚îî‚îÄ‚îÄ The project's main documentation file, providing an overview, installation instructions, and usage guides.
‚îú‚îÄ‚îÄ **clean_data_with_threshold.py**:
‚îÇ   ‚îî‚îÄ‚îÄ A Python script used to clean the dataset based on a predefined threshold.
‚îú‚îÄ‚îÄ **config.py**:
‚îÇ   ‚îî‚îÄ‚îÄ A configuration file that holds various settings.
‚îú‚îÄ‚îÄ **download_data_and_and_processing.ipynb**:
‚îÇ   ‚îî‚îÄ‚îÄ A Jupyter Notebook file used for downloading and processing datasets.
‚îú‚îÄ‚îÄ **experiment_part2 (1).py**:
‚îÇ   ‚îî‚îÄ‚îÄ A Python script that infers the second part of a multi-step experiment.Related to section 5.2 and 5.3
‚îú‚îÄ‚îÄ **generate_images.py**:
‚îÇ   ‚îî‚îÄ‚îÄ A Python script for generally generating images using the trained model. It also serves as the first step of "section 5.1."
‚îú‚îÄ‚îÄ **postprocess.py**:
‚îÇ   ‚îî‚îÄ‚îÄ A script for post-processing model outputs.Important for all figures.
‚îú‚îÄ‚îÄ **share.py**:
‚îÇ   ‚îî‚îÄ‚îÄ A Python script used to share the model.
‚îú‚îÄ‚îÄ **split.py**:
‚îÇ   ‚îî‚îÄ‚îÄ A script used for splitting results. Related to section 5 all figures and tables.
‚îú‚îÄ‚îÄ **susdefine.py**:
‚îÇ   ‚îî‚îÄ‚îÄ A Python script for section 5.3 part 1
‚îú‚îÄ‚îÄ **train-postprocess (1).ipynb**:
    ‚îî‚îÄ‚îÄ A Jupyter Notebook file containing training logs and result logs.


Project Workflow
The core workflow of this project includes data preparation, training, and generation.
 Step 1: Navigate to the Project Directory
First, use the cd command in your terminal to navigate to the project's root directory. 
cd dualcontrolnet3d
Step 2: Data Preparation
See data-download notebook. Make sure you have the necessary scripts to acquire and preprocess data from Mapbox and OpenStreetMap.
Then use clean_data_with_threshold.py to clean the data.
Step 3: Model Training
See first few blocks in train-postprocess notebook. Training requires an A100 GPU for optimal performance. During training, the model is optimized by combining Geospatial Consistency Loss. Once a epoch is trained, a checkpoint file (larger than 8GB) will be in the folder.
Step 4: Image Generation
Use the generate_images.py script to batch-generate images. The script will automatically load the model, process the input images, and generate outputs based on the input you downloaded and cleaned.
python generate_images.py--this is first part code for section 5.1
The generated images will be automatically saved in the written folder.
Script Configuration Parameters
You can customize your generation tasks by editing the main() function in the generate_images.py file. The primary parameters you can modify are:
test_folder: The path to the folder containing input images.
prompt_csv: The path to the CSV file containing metadata and prompts.
output_dir: The output directory where generated images will be saved.
a_prompt: An additional positive prompt to improve image quality.
n_prompt: A negative prompt to exclude unwanted elements.
num_samples: The number of images to generate per run.
image_resolution: The resolution of the output images.
ddim_steps: The number of DDIM diffusion steps.
scale: The strength of unconditional guidance.
resume: If set to True, the script will skip already generated images, allowing for a seamless restart.
Step 5: Image Evaluation metrics
The core metrics are calculated using several Python script from evaluate folder. (evaluate1.py,evaluate2.py,evaluate3.py). Those file will read the generated images and compare them against real images or compare between the generated land use and satellite images to compute the reported values.
Generate the images first and run the evaluation script. The script will output the calculated values for each metric.
Note: The Fr√©chet Inception Distance (FID), Average Density, Average Diversity, Average Design metric specifically requires a set of real remote sensing images or land use images as input to fairly evaluate the overall image realism and generation quality. Also, in the evaluate1.py, the inception model is crucial to calculate the numbers, prepare enough space for it.
Step 6: Postprocess
This is a step for figures in section 5, after generation steps please conduct split.py and then postprocess.py.
Step 7: Review Logs and Analysis
Some metric logs and training logs, including the output for orlando cosine consistency loss, can be found in train-postprocess Jupyter Notebook.



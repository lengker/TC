# This file is used to configure the training parameters
# Modify this configuration according to your own dataset

class Config:
    # Dataset paths
    data_path = "./dataset/"  # Your dataset path
    save_path = "./checkpoints/"  # Model save path
    result_path = "./result/"  # Result save path
    tensorboard_path = "./tensorboard/"  # Tensorboard log path
    load_path = save_path + "xxx.pth"  # Pretrained model path
    save_path_code = "_"

    # Training parameters
    workers = 8  # number of data loading workers
    epochs = 100  # number of total epochs to run
    batch_size = 1  # batch size
    learning_rate = 1e-4  # initial learning rate
    momentum = 0.9  # momentum
    classes = 2  # the number of classes (background + foreground)
    img_size = 1024  # the input size of model (SAM default: 1024)
    train_split = "train"  # the file name of training set
    val_split = "val"  # the file name of validation set
    test_split = "test"  # the file name of testing set
    crop = None  # the cropped image size (None for no crop)
    eval_freq = 1  # the frequency of evaluate the model
    save_freq = 10  # the frequency of saving the model
    device = "cuda"  # training device, cpu or cuda
    cuda = "on"  # switch on/off cuda option
    gray = "no"  # the type of input image ("yes" for grayscale, "no" for RGB)
    img_channel = 3  # the channel of input image (1 for grayscale, 3 for RGB)
    eval_mode = "mask_slice"  # the mode when evaluate the model
    pre_trained = False  # whether to load pretrained model
    mode = "train"  # "train" or "test"
    visual = False  # whether to visualize results
    modelname = "SAM"  # model name

# ==================================================================================================
def get_config(task="default"):
    """
    Get configuration for a specific task.
    You can add your own task configurations here.
    """
    if task == "default":
        return Config()
    else:
        # Add your custom task configurations here
        # Example:
        # if task == "your_task":
        #     config = Config()
        #     config.data_path = "./your_dataset/"
        #     return config
        return Config()

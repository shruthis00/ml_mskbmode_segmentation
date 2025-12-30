import tkinter as tk
import numpy as np
from tkinter import filedialog
import os
import subprocess

global slicer_fname
global data_fname

def choose_file(label):
    filename = filedialog.askopenfilename(initialdir = os.getcwd(),
                                          title = "Select a File",
                                          filetypes = ((".mat files",
                                                        "*.mat*"),
                                                       ("all files",
                                                        "*.*")))
     
    # Change label contents
    label.configure(text="Path: "+filename)
    print("hi")

    return

def choose_dir(label):
    filename = filedialog.askdirectory(initialdir = os.getcwd(),
                                          title = "Select a File")
    # Change label contents
    label.configure(text="Path: "+filename)
    print("hi")

    return

def launch_func():
    # populate template with slicer path and image path
    
    fdata = data_label.cget("text")
    slicer_path = slicer_fname #slicer_label.cget("text")
    sliceroutput_fname = [fdata, "_slicervolume.nrrd"] # --no-splash --no-main-window
    segmentoutput_fname = [fdata, "manual_segmentation/"]
    repo_path = os.path.dirname(os.path.realpath(__file__))

    # slicer command
    env_name = "timuscle_env"

    # construct a temporary bash script here
    # ./Slicer --python-script '/hpc/group/ultrasound/ss1294/repos/ai-segmentation/rawfile_IQ_to_nrrd.py'
    
    # The command you want to run
    # Example: running a script or a specific CLI tool
    os.chdir(slicer_path)
    # cmd = ["conda", "run", "--no-capture-output", "-n", env_name, "./Slicer --python-script", repo_path + "/image_to_nrrd.py", sliceroutput_fname]

    # try:
    #     # popen so that this doesn't hang
    #     subprocess.Popen(cmd)
    #     print(f"Started slicer volume generation: {env_name}")
    # except Exception as e:
    #     print(f"Error launching process: {e}")


    # # now launch segmentation given that the slicer volume has been created
    # cmd = ["conda", "run", "--no-capture-output", "-n", env_name, "python", "unet_inference.py", "--raw_file", sliceroutput_fname, "--output", segmentoutput_fname, "--images --model", repo_path + "/UNet_cuda_1.pt"]

    # try:
    #     subprocess.Popen(cmd)
    #     print(f"Started slicer volume generation: {env_name}")
    # except Exception as e:
    #     print(f"Error launching process: {e}")
    
    # return

if __name__ == "__main__":

    ## construct the menu
    root = tk.Tk()
    root.option_add( "*font", "lucida 13" )
    root.title("Segmentation Tool Launch Window")

    root_w = 500
    root_h = 400

    num_rows = 3
    num_col = 2

    frame_w = root_w / num_col
    frame_h = root_h / num_rows

    root.geometry = "{}x{}".format(root_w, root_h)

    root.columnconfigure(1, weight=1)
    root.columnconfigure(2, weight=1)

    # Allow rows 1, 2, and 3 to grow
    root.rowconfigure(1, weight=1)
    root.rowconfigure(2, weight=1)
    root.rowconfigure(3, weight=1)
    # configure frames
    # mainframe = tk.Frame(
    #     root,
    #     width=frame_w,
    #     height=frame_h,
    #     padx=10,
    #     pady=10,
    #     highlightbackground="darkgray",
    #     highlightthickness=2,
    # )
    # mainframe.grid(row=0, column=0, sticky="nsew")

    ######## top left : homing and freedrive #########
    # home_text = tk.Label(
        # root, text="Choose ", justify="left", anchor="w"
    # )

    data_label = tk.Label(root, text="", width=20, anchor="center")
    data_button = tk.Button(
        root,
        text="Choose data file",
        anchor="center",
        command=lambda: choose_file(data_label),
        bg="#C0C0C0",
        width=20,
    )

    slicer_label = tk.Label(root, text="", width=20, anchor="center")
    slicer_button = tk.Button(
        root,
        text="Choose Slicer Path",
        anchor="center",
        command=lambda: choose_dir(slicer_label),
        bg="#C0C0C0",
        width=20,
    )

    launch_button = tk.Button(
        root,
        text="Launch segmentation",
        anchor="center",
        command=launch_func,
        bg="#D35660",
        width=20,
    )

    data_button.grid(column=1, row=1,sticky="nsew")
    data_label.grid(column=2,row=1,sticky="nsew")

    slicer_button.grid(column=1, row=2,sticky="nsew")
    slicer_label.grid(column=2,row=2,sticky="nsew")
    
    launch_button.grid(column=1, row=3,sticky="nsew")

    root.mainloop()

    # shutdown_clicked = False

    # # accurately represent RTDE sampling frequency
    # rtde_fs = 125
    # t = np.arange(0,2,1/rtde_fs)
    # force = np.zeros((len(t),3))
    # # generate some dummy traces for force
    # for i in range(0,3):
    #     force[:,i] = np.random.randint(-2,high=2,size=(1,len(t))) /2
    
    # # force = np.tile(np.array([np.arange(0, 30, 2)]).transpose(), (1, 3))
    # torque = np.empty((len(t),3))
    # torque[:] = np.nan
    # # torque = np.tile(np.array([np.arange(0,0,1)]).transpose(), (1, 3))

    # print(np.shape(force))

    # while shutdown_clicked == False:
    #     shutdown_clicked, rotate = menu.window_update(state)
    #     menu.plot_update(t, force, torque)

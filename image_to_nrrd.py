import numpy as np
import vtk
import argparse
import sys
import pip

# slicer.mrmlScene.Clear()

from typing import Literal
import logging

logger = logging.getLogger(__name__)

class TIMException(Exception): pass

def __loadiq_bulksave__(fdir, justim):
    """Helper function to load IQ data assuming MODULAR_V2 format"""
    from hdf5storage import loadmat
    import numpy as np
    import os
    import re

    # find pname
    allfiles = [file for file in os.listdir(fdir) if ("IQ" in file) and (".bin" in file)]
    firstfile = allfiles[0]
    match_strs = re.search(r'([0-9.]+)_([0-9.]+)_IQ*',firstfile)
    pname = match_strs.group(1) + "_" + match_strs.group(2)

    parfile = os.path.join(fdir, pname + ".mat")
    ifile = os.path.join(fdir, pname + "_IQreal.bin")
    qfile = os.path.join(fdir, pname + "_IQimag.bin")

    parexist = os.path.exists(parfile)
    iexist = os.path.exists(ifile)
    qexist = os.path.exists(qfile)

    if not parexist: 
        logger.exception(TIMException(f"Necessary parameter file doesn't exist: {parfile}"))
    if not iexist: 
        logger.exception(TIMException(f"Necessary I bin file doesn't exist: {ifile}"))
    if not qexist: 
        logger.exception(TIMException(f"Necessary Q bin file doesn't exist: {qfile}"))

    params = loadmat(parfile, simplify_cells=True)['saveparams']
    pdata = params['track_params']['pdata']['PData']
    track = params['track_params']
    nref = int(track['Nrefs'])
    nens = int(track['Nensemble'])
    na = int(track['na'])

    # Calculate the shape of the tensor
    shape = np.array([
        pdata['Size'][0],   # num axial 
        pdata['Size'][1],   # num lateral
        na,                 # number of angles
        (nens + nref),      # number of reps
        track['numrot']     # num rotation angles
        ])
    
    logger.info(f"Loading IQ tensor with shape {str(shape)}")

    if justim:
        # load data from binary file
        try:
            logger.info(f"Attemping to open files...")
            idata = np.memmap(ifile, mode='r', dtype=np.int32).reshape(shape, order='F')
            qdata = np.memmap(qfile, mode='r', dtype=np.int32).reshape(shape, order='F')
            logger.info(f"Sucessfully opened binary files")

            logger.info("Subslicing and averaging reference frames")
            idata = np.mean(idata[:,:,:,:nref,:], axis=(2,3))
            qdata = np.mean(qdata[:,:,:,:nref,:], axis=(2,3))
            logger.info("Successfully truncated images")
        except Exception as e: logger.exception(e)

        IQ = idata + 1j*qdata
        del idata, qdata

        IQ = np.ascontiguousarray(IQ.transpose((2, 0, 1)))

        # calculate the dimensions
        dims = {
            'rot_deg'   : 180 * np.arange(track['numrot'])/track['numrot'],
            'axial_mm'  : 1E3*params['lambda'] * (pdata['Origin'][2] + pdata['PDelta'][2]*np.arange(pdata['Size'][0])),
            'lat_mm'    : 1E3*params['lambda'] * (pdata['Origin'][0] + pdata['PDelta'][0]*np.arange(pdata['Size'][1]))
        }

        env = np.abs(IQ[:,:,:].transpose(1,0,2))
        image = 20*np.log10(env/np.percentile(env, 99))

        return image, dims

    else:
        # load data from binary file
        try:
            logger.info(f"Attemping to open files...")
            N = np.prod(shape)
            idata = np.fromfile(ifile, count=N, dtype=np.int32)
            qdata = np.fromfile(qfile, count=N, dtype=np.int32)
            logger.info(f"Sucessfully opened binary files")
        except Exception as e: logger.exception(e)

        # Attempt to reshape data
        try:
            logger.info(f"Reshaping data and changing format...")
            idata = idata.reshape(shape, order='F').astype(float)
            qdata = qdata.reshape(shape, order='F').astype(float)
            logger.info(f"Sucsessfully reshaped data and changed format...")
        except Exception as e:logger.exception(e)

        IQ = idata + 1j*qdata
        del idata, qdata

        IQ = np.ascontiguousarray(IQ.transpose((4, 3, 2, 0, 1)))

        # calculate the dimensions
        dims = {
            'rot_deg'   : 180 * np.arange(track['numrot'])/track['numrot'],
            'reps_ind'  : np.arange(nens + nref),
            'steer_deg' : track['ddeg'] * (np.arange(na)-(na-1)/2),
            'axial_mm'  : 1E3*params['lambda'] * (pdata['Origin'][2] + pdata['PDelta'][2]*np.arange(pdata['Size'][0])),
            'lat_mm'    : 1E3*params['lambda'] * (pdata['Origin'][0] + pdata['PDelta'][0]*np.arange(pdata['Size'][1]))
        }

        env = np.abs(IQ[:,:,:].transpose(1,0,2))
        image = 20*np.log10(env/np.percentile(env, 99))

        return image, dims
    
def __loadiq_manysave__(fdir, justim):
    """Helper function to load IQ data assuming MODULAR_V2 format"""
    from hdf5storage import loadmat
    import numpy as np
    import os
    import re

    # fine pname
    allfiles = [file for file in os.listdir(fdir) if ("IQ" in file) and (".bin" in file)]
    firstfile = allfiles[0]
    match_strs = re.search(r'([0-9.]+)_([0-9.]+)_IQ*',firstfile)
    pname = match_strs.group(1) + "_" + match_strs.group(2)

    parfile = os.path.join(fdir, pname + ".mat")
    ifile = os.path.join(fdir, pname + "_IQreal.bin")
    qfile = os.path.join(fdir, pname + "_IQimag.bin")

    parexist = os.path.exists(parfile)
    iexist = os.path.exists(ifile)
    qexist = os.path.exists(qfile)

    if not parexist: raise FileNotFoundError(f"Necessary parameter file doesn't exist: {parfile}")
    if not iexist: raise FileNotFoundError(f"Necessary I bin file doesn't exist: {ifile}")
    if not qexist: raise FileNotFoundError(f"Necessary Q bin file doesn't exist: {qfile}")

    params = loadmat(parfile, simplify_cells=True)['saveparams']

    ddeg = np.abs(params['TX'][0]['Steer'][0]*180/np.pi)
    pdata = params['PData']
    nref = int(params['Nrefs'])
    nens = int(params['Nensemble'])
    na = int(params['Nangles'])
    nrot = int(params['numRotations'])

    allparfiles = [file for file in os.listdir(fdir) if ("RF" not in file) and (".mat" in file)]
    allparfiles.sort()

    if len(allparfiles) != nrot: raise TIMException(f"Expected {nrot} parameter files but found {len(allparfiles)} instead")
    
    # Calculate the shape of the tensor
    shape = np.array([
        pdata['Size'][0],   # num axial 
        pdata['Size'][1],   # num lateral
        na,                 # number of angles
        (nens + nref)       # number of reps
        ])
    
    logger.info(f"Loading IQ tensor with shape {str(shape)}")

    IDATA = []
    QDATA = []
    for parfile in allparfiles:
        # load data from binary file
        ifile = os.path.join(fdir, parfile[:-4] + "_IQreal.bin")
        qfile = os.path.join(fdir, parfile[:-4] + "_IQimag.bin")

        try:
            logger.info(f"Attemping to open files...")
            N = np.prod(shape)
            idata = np.fromfile(ifile, count=N, dtype=np.int32)
            qdata = np.fromfile(qfile, count=N, dtype=np.int32)
            logger.info(f"Sucessfully opened binary files")
        except Exception as e: logger.exception(e)

        # Attempt to reshape data
        try:
            logger.info(f"Reshaping data and changing format...")
            idata = idata.reshape(shape, order='F').astype(float)
            qdata = qdata.reshape(shape, order='F').astype(float)
            logger.info(f"Sucsessfully reshaped data and changed format...")
        except Exception as e:logger.exception(e)

        IDATA.append(idata)
        QDATA.append(qdata)

    if justim:
        # load data from binary file
        IDATA = np.array(IDATA)
        QDATA = np.array(QDATA)

        try:
            logger.info("Subslicing and averaging reference frames")
            IDATA = np.mean(IDATA[:,:,:,:nref,:], axis=(3,4))
            QDATA = np.mean(QDATA[:,:,:,:nref,:], axis=(3,4))
            logger.info("Successfully truncated images")
        except Exception as e: logger.exception(e)

        IQ = IDATA + 1j * QDATA
        del IDATA, QDATA

        IQ = np.ascontiguousarray(IQ.transpose((0,1,2)))

        # calculate the dimensions
        dims = {
            'rot_deg'   : 180 * np.arange(nrot)/nrot,
            'axial_mm'  : 1E3*params['lambda'] * (pdata['Origin'][2] + pdata['PDelta'][2]*np.arange(pdata['Size'][0])),
            'lat_mm'    : 1E3*params['lambda'] * (pdata['Origin'][0] + pdata['PDelta'][0]*np.arange(pdata['Size'][1]))
        }

        env = np.abs(IQ[:,:,:].transpose(1,0,2))
        image = 20*np.log10(env/np.percentile(env, 99))

        return image, dims
    
    else:
        
        IDATA = np.array(IDATA)
        QDATA = np.array(QDATA)
        IQ = IDATA + 1j * QDATA

        del IDATA, QDATA

        IQ = np.ascontiguousarray(IQ.transpose((0, 4, 3, 1, 2)))

        # calculate the dimensions
        dims = {
            'rot_deg'   : 180 * np.arange(nrot)/nrot,
            'reps_ind'  : np.arange(nens + nref),
            'steer_deg' : ddeg * (np.arange(na)-(na-1)/2),
            'axial_mm'  : 1E3*params['lambda'] * (pdata['Origin'][2] + pdata['PDelta'][2]*np.arange(pdata['Size'][0])),
            'lat_mm'    : 1E3*params['lambda'] * (pdata['Origin'][0] + pdata['PDelta'][0]*np.arange(pdata['Size'][1]))
        }

        env = np.abs(IQ[:,:,:].transpose(1,0,2))
        image = 20*np.log10(env/np.percentile(env, 99))

        return image, dims


def load_imageset(fdir, format:Literal["manysave", "bulksave"]="bulksave", justim:bool=False):

    """Load images from specified file path
    
    Parameters:
    ----
    `fdir`: the directory containing the data

    Returns:
    ----
    `image data`: a tensor of image data as a numpy array
    `dims`: a dictionary of dimension names, units, and positions
    """
    print(format)
    if format == "mat":
        import scipy as sp
        import numpy as np
        # fdir = 'test_data/bmode_mat.mat'
        matdata = sp.io.loadmat(fdir)

        axial_var = np.transpose(np.array(matdata['axial']))
        lat_var = np.transpose(np.array(matdata['lat']))
        data_var = np.transpose(np.array(matdata['images']))

        image = np.transpose(data_var, (2,0,1))
        dims = {'lat_mm': lat_var, 'axial_mm':axial_var}

        return image, dims

    elif format == "bulksave": return __loadiq_bulksave__(fdir, justim=justim)
    elif format == "manysave": return __loadiq_manysave__(fdir, justim=justim)
    else:
        raise ValueError('Invalid format provided')


def main(args):
    # load data from file
    [image,dims] = load_imageset(args.input, format=args.format, justim=True)
        
    lat = dims['lat_mm']
    axial = dims['axial_mm']

    print("Initializing volume in slicer")
    nodeName = "MyNewVolume"
    imageSize = image.shape[::-1]
    voxelType=vtk.VTK_FLOAT
    imageOrigin = [lat[-1], 0, axial[-1]]
    imageSpacing = [lat[1]-lat[0], 5, axial[1]-axial[0]]
    imageDirections = [[-1,0,0], [0,1,0], [0,0,-1]]
    fillVoxelValue = 0

    # Create an empty image volume, filled with fillVoxelValue
    print("Creating empty image volume")
    imageData = vtk.vtkImageData()
    imageData.SetDimensions(imageSize)
    imageData.AllocateScalars(voxelType, 1)
    imageData.GetPointData().GetScalars().Fill(fillVoxelValue)

    # Create volume node
    print("Creating volume node")
    volumeNode = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLScalarVolumeNode", nodeName)
    volumeNode.SetOrigin(imageOrigin)
    volumeNode.SetSpacing(imageSpacing)
    volumeNode.SetIJKToRASDirections(imageDirections)
    volumeNode.SetAndObserveImageData(imageData)
    volumeNode.CreateDefaultDisplayNodes()
    volumeNode.CreateDefaultStorageNode()

    print("Turning volume into array")
    voxels = slicer.util.arrayFromVolume(volumeNode)
    voxels[:] = voxels + image
    slicer.util.arrayFromVolumeModified(volumeNode)

    # slicer.util.setSliceViewerLayers(background=volumeNode)
    # volumeNode.GetScalarVolumeDisplayNode().AutoWindowLevelOff()
    # volumeNode.GetScalarVolumeDisplayNode().SetWindowLevel(-35,5)

    slicer.util.exportNode(volumeNode, args.output)
    sys.exit()
    
if __name__ == "__main__":

    pip.main(['install','hdf5storage'])
    args = argparse.Namespace(
        input=sys.argv[1],
        output=sys.argv[2],
        format=sys.argv[3],
    )

    main(args)

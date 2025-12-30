"""This script contains helper functions used to read data for the segmentation project as of 2024-08-19"""

from typing import Literal
import logging

logger = logging.getLogger(__name__)

class TIMException(Exception): pass

def __loadiq_bulksave__(fdir, pname, justim):
    """Helper function to load IQ data assuming MODULAR_V2 format"""
    from hdf5storage import loadmat
    import numpy as np
    import os

    parfile = os.path.join(fdir, pname + ".mat")
    ifile = os.path.join(fdir, pname + "_IQreal.bin")
    qfile = os.path.join(fdir, pname + "_IQimag.bin")

    parexist = os.path.exists(parfile)
    iexist = os.path.exists(ifile)
    qexist = os.path.exists(qfile)

    if not parexist: 
        logger.exception(TIMException(f"Necesary parameter file doesn't exist: {parfile}"))
    if not iexist: 
        logger.exception(TIMException(f"Necesary I bin file doesn't exist: {ifile}"))
    if not qexist: 
        logger.exception(TIMException(f"Necesary Q bin file doesn't exist: {qfile}"))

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

        return IQ, dims, params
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

        return IQ, dims, params

def __loadiq_manysave__(fdir, pname):
    """Helper function to load IQ data assuming MODULAR_V2 format"""
    from hdf5storage import loadmat
    import numpy as np
    import os

    parfile = os.path.join(fdir, pname + ".mat")
    ifile = os.path.join(fdir, pname + "_IQreal.bin")
    qfile = os.path.join(fdir, pname + "_IQimag.bin")

    parexist = os.path.exists(parfile)
    iexist = os.path.exists(ifile)
    qexist = os.path.exists(qfile)

    if not parexist: raise FileNotFoundError(f"Necesary parameter file doesn't exist: {parfile}")
    if not iexist: raise FileNotFoundError(f"Necesary I bin file doesn't exist: {ifile}")
    if not qexist: raise FileNotFoundError(f"Necesary Q bin file doesn't exist: {qfile}")

    params = loadmat(parfile, simplify_cells=True)['saveparams']

    ddeg = np.abs(params['TX'][0]['Steer'][0]*180/np.pi)
    pdata = params['PData']
    nref = int(params['Nrefs'])
    nens = int(params['Nensemble'])
    na = int(params['Nangles'])
    nrot = int(params['numRotations'])

    allparfiles = [file for file in os.listdir(fdir) if ("RF" not in file) and (".mat" in file)]
    allparfiles.sort()

    if len(allparfiles) != nrot: raise TIMException(f"Expected {track['numrot']} parameter files but found {len(allparfiles)} instead")
    
    # Calculate the shape of the tensor
    shape = np.array([
        pdata['Size'][0],   # num axial 
        pdata['Size'][1],   # num lateral
        na,                 # number of angles
        (nens + nref)      # number of reps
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

    return IQ, dims, params


def loadiqdset(fdir, pname, format:Literal["manysave", "bulksave"]="bulksave", justim:bool=False):
    """Load raw data from a typical TIMuscle dataset
    
    Parameters:
    ----
    `fdir`: the directory containing the data
    `pname`: the name of the first parameter file
    `format`: the format of the dataset
        `manysave`: load all parameter and IQ files in the selected directory assuming SPUSH_MANGLE format
        `bulksave`: load the spcified IQ file in the given directory assuming MODULAR_V2 format
    
    Returns:
    ----
    `IQ`: a tensor of IQ data as a numpy array of complex data
    `dims`: a dictionary of dimension names, units, and positions
    `params`: the original parameter file for this dataset
    """
    
    if format == "bulksave": return __loadiq_bulksave__(fdir, pname, justim=justim)
    if format == "manysave": return __loadiq_manysave__(fdir, pname)

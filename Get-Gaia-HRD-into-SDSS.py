from gaiaxpy import generate, PhotometricSystem
import numpy as np
import pandas as pd
import pickle
phot_system = PhotometricSystem.SDSS

g = pd.read_csv('/Volumes/Oy/WDMS/Gaiacmdinput.csv')
iMag = []
rminusz = []
iminusz = []
for i in range(len(g)):
    generated_data = generate([g['source_id'][i]], phot_system, save_file=False)
    d = 1000/g['parallax'][i]
    iabsmag = generated_data['Sdss_mag_i'][0] - 5*np.log10(d/10)
    rzcolor = generated_data['Sdss_mag_r'][0] - generated_data['Sdss_mag_z'][0]
    izcolor = generated_data['Sdss_mag_i'][0] - generated_data['Sdss_mag_z'][0]
    iMag.append(iabsmag)
    rminusz.append(rzcolor)
    iminusz.append(izcolor)
    if i % 100 == 0:
        pickle.dump([iMag,rminusz,iminusz], open('Gaia-SDSS-Std-cmd-data.pkl','wb'))
        print(i)
import streamlit as st
import pandas as pd
import folium 
from streamlit_folium import st_folium
import numpy as np
import matplotlib.pyplot as plt



from math import radians, cos, sin, asin, sqrt
def haversine(lon1, lat1, lon2, lat2):
    lon1, lat1, lon2, lat2 = map(radians, [lon1, lat1, lon2, lat2]) 
    dlon = lon2 - lon1 
    dlat = lat2 - lat1 
    a = sin(dlat/2)**2 + cos(lat1) * cos(lat2) * sin(dlon/2)**2
    c = 2 * asin(sqrt(a)) 
    r = 6371 
    return c * r


from scipy.signal import butter, filtfilt
def butter_lowpass_filter(data, cutoff, nyq, order):
    normal_cutoff = cutoff / nyq
    b, a = butter(order, normal_cutoff, btype='low', analog=False)
    y = filtfilt(b, a, data)
    return y


def butter_bandpass_filter(data, lowcut, highcut, fs, order=3):
    nyq = fs / 2
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='band')
    return filtfilt(b, a, data)




df_Gps = pd.read_csv("GpsData.csv")
df_Linear = pd.read_csv("LinearData.csv")



df_Gps = df_Gps[df_Gps['Horizontal Accuracy (m)'] < 5]
df_Gps = df_Gps.reset_index(drop=True)

data = df_Linear['Y (m/s^2)'] 
T_tot = df_Linear['Time (s)'].max() 
n = len(df_Linear['Time (s)'])      
fs = n/T_tot                                
nyq = fs/2                                 
order = 3
cutoff = 1/0.5 
data_filt = butter_bandpass_filter(data, 0.8, 3.0, fs, order = 3) 



def kokonaismatka(df_Gps):
    distances = [0.0]
    total_distance = 0.0
    for i in range(1, len(df_Gps)):
        lat1 = df_Gps.loc[i-1, 'Latitude (°)']
        lon1 = df_Gps.loc[i-1, 'Longitude (°)']
        lat2 = df_Gps.loc[i, 'Latitude (°)']
        lon2 = df_Gps.loc[i, 'Longitude (°)']

        d = haversine(lon1, lat1, lon2, lat2) * 1000 
        total_distance += d
        distances.append(d)
        
    df_Gps['Distance_calc'] = distances   #Lisätään etäisyydet 
    df_Gps['total_distance'] = df_Gps['Distance_calc'].cumsum() 
    return total_distance, df_Gps

total_distance, df_Gps = kokonaismatka(df_Gps) 



askeleet = 0
for i in range(n-1):
    if data_filt[i]/data_filt[i+1] <0:
        askeleet = askeleet + 1/2 
askeleenpituus = np.round((total_distance / askeleet),2)  




dt = 1 / fs
f = np.asarray(data_filt)
f = f - np.mean(f)  

N = len(f)
fourier = np.fft.fft(f, N)

power = (np.abs(fourier) ** 2) / N
freq = np.fft.fftfreq(N, dt)

L = np.arange(1, N // 2)

PSD = np.array([freq[L], power[L]])

mask = (freq[L] >= 0.8) & (freq[L] <= 3.0)
if np.any(mask):
    idx = np.argmax(power[L][mask])
    f_max = freq[L][mask][idx]
else:
    idx = np.argmax(power[L])
    f_max = freq[L][idx]

max_freq = np.round(f_max, 2)

askeleetFFT = int(np.round(f_max * T_tot))
if askeleetFFT <= 0:
    askeleetFFT = 1

askeleenpituusFFT = np.round((total_distance / askeleetFFT), 2)
keskinopeus = df_Gps['Velocity (m/s)'].mean()

st.title('Matka projektia varten')

st.header('Kiihtyvyysdata')

fig, ax = plt.subplots()
ax.plot(df_Linear['Time (s)'], data, label='Alkuperäinen data')
ax.plot(df_Linear['Time (s)'], data_filt, label='Suodatettu data')
ax.set_title("Kiihtyvyysdata")
ax.set_xlabel('Time (s)')
ax.set_ylabel('Linear Acceleration Y (m/s^2)')
ax.legend()
st.pyplot(fig)


st.header('Kartta')

lat1 = df_Gps['Latitude (°)'].mean()
lon1 = df_Gps['Longitude (°)'].mean()

my_map = folium.Map(location=[lat1, lon1], zoom_start=15)

folium.PolyLine(df_Gps[['Latitude (°)', 'Longitude (°)']], color='green', weight = 2).add_to(my_map)
st_map = st_folium(my_map, width=900, height=650)

st.header('Reitin pituus')

st.text(f'Kokonaismatka on {total_distance:.2f} metriä')

fig3, ax3 = plt.subplots()
ax3.plot(df_Gps['Time (s)'], df_Gps['total_distance'])
ax3.set_title("Kuljettu matka")
ax3.set_xlabel('Aika (s)')
ax3.set_ylabel('Kokonaismatka (m)')
ax3.grid()
st.pyplot(fig3)

st.header('Fourier-analyysi kiihtyvyysdatasta')
fig, ax = plt.subplots()
ax.plot(PSD[0,:], PSD[1,:])
ax.set_title(f'Tehospektri')
ax.axis([0,3,0,np.max(PSD[1,:])*1.1 ])
ax.set_xlabel('Taajuus (Hz)')
ax.set_ylabel('Teho')
ax.grid()
st.pyplot(fig)

st.text(f"Tehokkain taajuus : {max_freq} Hz")
st.text(f"Askeleiden määrä : {askeleetFFT: .0f}")
st.text(f"Keskinopeus on {keskinopeus: .2f} m/s")
st.text(f"Askeleen pituus suodatetusta datasta on : {askeleenpituusFFT} m")
st.text('Askelmäärä heittää, koska lopussa juoksin ja tämä vaikuttaa fourierilla laskettuun askelmäärään. ')


st.header('Askeleiden määrä, -pituus ja keskinopeus')
st.text(f'Askeleiden määrä on : {askeleet: .0f}')
st.text(f'Askeleen pituus on : {askeleenpituus: .2f} metriä')



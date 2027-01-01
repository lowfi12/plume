# Plume

![Plume](docs/plume.png)


![CI](https://github.com/lowfi12/plume/actions/workflows/ci.yml/badge.svg)

Plume estimates how much NOx the two coal plants of Kosova A and Kosova B release in a year (14,338 tonnes in 2025). It uses satellite images and the electricity the plants made in every hour.

![Kosova A and B next to 22 US coal plants](docs/kosovo_vs_us.png)

New Madrid released 9,089 tonnes in 2023, which is more than any other power plant in the US, Kosova A and B together made about the same electricity in 2025 and released almost 60% more NOx into the environment.

## How do you get tonnes out of a picture

![NO2 over Obiliq through 2021](docs/year_2021.gif)

The satellite (TROPOMI, on Sentinel-5P) passes over Kosova once a day at around 13:30, and measures the NO2 above every patch of about 3.5 by 5.5 km, if you know how much NO2 is in the smoke and how fast the wind (ERA5) carries it, you know how much has to come out of the chimney. This is a very common method but it needed adjustments because:

1. Prishtina is 7 km from Kosova A and emits NO2 too. `two_plumes.py` fits the plants and the city at the same time, when the wind blows from the city over to the plants, it can still mix them up, so the cases when this happened had to be discarded (98 images)
2. The satellite barely notices half of the smoke over Obiliq (~55%) since it's so close to the ground, `38_plume_height.py` corrects it
3. One image isn't necessarily reliable. So all the images of a plant together are tasked with one thing, the kg of NOx per MWh of electricity, and the hourly power from ENTSO-E fills in a lot of the rest.

## Error rates

There's no hourly published measurements for Obiliq, so I tested the machine on 15 US plants. Each one was corrected using the other 14 plants (since they do have measurements, ergo supervised learning).

| | off by |
| --- | --- |
| a whole year | 10.7% |
| a month | 17.7% |
| a single image | 19.9% |

^ These are the error rates. (probably a bit worse on new plants, since I chose the method on these 15)

For Obiliq in 2025, the range is 12,590 to 17,966 tonnes, with the official calculated (rather than measured) number being 14,681. I also took the most forgiving estimate possible (12,590), and Obiliq still ranks itself as dirtier than all 22 US plants for the amount of electricity it produces.

- I initially used Decision Trees: ~23.7% off per image
- One number learned from the US plants, once corrected with height, drops it to about 19.9% (which is the best, so Plume uses this)
- Afterwards, I created a neural network trained on 2,000 synthetic plants: ~20.2%
- I attempted to use NASA's TROPOMI MINDS, but there was virtually no difference.
## Run

Needs Python 3.11 or newer.


```
git clone https://github.com/lowfi12/plume.git
cd plume
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env
pytest
```

The tests don't need any data. For the rest you need free accounts at NASA Earthdata, Copernicus, the EPA and ENTSO-E, and the keys go in `.env`. Then run these in order:

```
python scripts/06_get_campd.py
python scripts/04_get_tropomi.py
python scripts/04_02_retrytropomi.py
python scripts/05_get_era5.py
python scripts/05_02_get_us_era5.py
python scripts/03_get_power.py
python scripts/03_02_get_units.py
python scripts/10_run_physics.py obiliq
python scripts/10_run_physics.py us
python scripts/11_compare_us.py
python scripts/12_split_city.py
python scripts/13_split_us.py
python scripts/30_train.py
python scripts/38_plume_height.py
python scripts/39_obiliq.py
python scripts/45_yearly.py
```

### Credits 
I used [Beirle et al. 2023](https://essd.copernicus.org/articles/15/3051/2023/), [Meier et al. 2024](https://acp.copernicus.org/articles/24/7667/2024/) and the [ddeq](https://gmd.copernicus.org/articles/17/4773/2024/) library. The official number is from the [2025 air report](https://ammk-rks.net/assets/cms/uploads/files/Raport%20per%20gjendjen%20e%20ajrit%202025.pdf).


### P.s
Vaken 


[Plume by Ecco2k](https://www.youtube.com/watch?v=GvQ8x4M3Fk0)
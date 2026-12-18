# Stored products

`profiterol` keeps what it makes on disk, so that a second run on the same data takes seconds rather than minutes, and so that stored data can be fitted without CIAO. This page lists what the *Chandra* reduction does and where each product is kept.

## The store

By default (`store=True`), the products are kept in the folder `store_path`, `profiterol_products` in the working directory unless given. It holds

| folder | contents |
|---|---|
| `<obsid>/` | the products of the reduction of each *Chandra* observation (see below) |
| `reduced/` | the binned data of each observation (counts, exposure, background and PSF matrices per band and annulus), under a hash of their inputs |
| `emission/` | the emission tables, under a hash of the responses, the settings and the code that builds them; `emission/tilted/` holds those for the cross-calibration tilt |
| `auxiliary/` | the absorbing columns already looked up (`nh.json`) |

Each product is reused if what made it is unchanged, and made again otherwise. With `store=False`, the products are made in a temporary folder that lasts as long as the observation object.

The maps of the Galactic absorption are kept elsewhere, in `~/.profiterol/auxiliary`, or in the folder given by the `PROFITEROL_AUXILIARY` environment variable (see [Installation](../start/installation.md#galactic-absorption)).

## The reduction of a *Chandra* observation

When a [`Chandra`](../api/xray.md) observation is added to a data collection, CIAO is run, within its own conda environment (`env`), in the following steps:

1. **chips**: ACIS-I (chips 0–3) if the centre falls on it, else the chip it falls on (`ccds` to choose);
2. **flares** (`clean=True`): `deflare` on the 9–12 keV light curve of the chips;
3. **point sources** (`detect=True`): `wavdetect` on a 0.5–7 keV image, ignoring the detections within `detect_exclude` (20 arcsec by default) of the centre, which are taken as the cluster core. The detections are written to `sources.reg` and added to the masks;
4. **flares again**, on the 0.5–7 keV light curve without the cluster (a circle of the outermost annulus) and the point sources;
5. **background events**: the blank-sky background, scaled on the 9–12 keV counts; with a physical background, also the stowed background (particles only), made on demand from the stored events;
6. **bands**, if not given: from the counts, for a target signal-to-noise ratio (see [Choose the energy bands](../howto/data.md#choose-the-energy-bands));
7. **responses**: a weighted ARF and RMF (`specextract`) from the events within the outermost annulus, without the masks and the point sources, so that they weigh only what is fitted;
8. **per band**: the counts image, the exposure map at the effective energy of the band (in seconds, with the vignetting), the background maps and the PSFs, simulated with MARX at the centre and on rings around it (`psf`; by default 6 and 12 positions at 0.4 and 0.8 times the outermost radius).

The event file is the level-2 output of `chandra_repro`; the auxiliary files its header names (aspect solution, bad pixels, mask) are looked for next to it.

## The files of an observation

The folder `<store_path>/<obsid>/` holds

| file | contents |
|---|---|
| `manifest.json` | what made the products: the checksum of the event file, the centre, the bands and the settings |
| `products.json` | the list of the products, relative to the folder |
| `events.fits` | the cleaned events of the chips used |
| `blanksky.fits`, `stowed.fits` | the blank-sky and stowed background events |
| `sources.reg` | the detected point sources, as a ds9 region file |
| `response.arf`, `response.rmf` | the weighted responses, with the spectrum and region they were extracted from |
| `band<k>_*_thresh.img`, `band<k>_exposure.fits` | the counts image and the exposure map of band `k` |
| `band<k>_particle_bgnd.img`, `band<k>_stowed_particle_bgnd.img` | the blank-sky and stowed background maps, scaled to the observation |
| `band<k>_blanksky_raw.img`, `band<k>_stowed_raw.img` | the raw background events per pixel, used for the [noise of the templates](../explanation/background.md#the-noise-of-the-templates) |
| `band<k>_psf<i>.psf` | the PSF of band `k` at position `i` |
| `lc_*.fits`, `gti_*.fits` | the light curves and good time intervals of the two flare-cleaning steps |
| `ciao.log` | the log of the CIAO tools run |

## Moving the store

Since `products.json` lists the files relative to their folder, the store can be moved, e.g. to a computing cluster, and read back there with `Chandra.reload` (see [Reuse the stored products](../howto/data.md#reuse-the-stored-products)), without the event file and without CIAO.

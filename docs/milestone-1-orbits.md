# Milestone 1: orbits, explained

A short guide to the orbital mechanics behind `orbsched orbits`, written for
a software engineer new to the field.

## Element sets: TLE and OMM

A satellite's orbit is published as a set of *mean elements*: inclination,
right ascension of the ascending node (RAAN), eccentricity, argument of
perigee, mean anomaly, mean motion, plus a drag term (BSTAR) and an epoch.
CelesTrak republishes the US Space Force catalog in two formats:

- **TLE** (two-line element set), the 1960s fixed-width format. Its catalog
  number field has only five digits, and the catalog is on track to pass
  100,000 objects within a few years.
- **OMM** (Orbit Mean-Elements Message), the CCSDS standard with the same
  content as CSV, JSON or XML. This project reads OMM CSV for that reason.

The elements are *mean* elements fitted for one propagator, SGP4. They are not
the osculating Keplerian elements from a textbook, and feeding them to a
two-body propagator gives errors of tens of kilometres. Always use SGP4.

## SGP4 and the TEME frame

SGP4 models the main perturbations on a LEO orbit: Earth's oblateness (J2 and
some higher terms), atmospheric drag through BSTAR, and lunar and solar
effects for higher orbits. It is fast and good to about 1 km at epoch, with
error growing by a few km per day. Starlink satellites manoeuvre, so their
element sets go stale faster than a passive object's.

SGP4 outputs positions in **TEME** (true equator, mean equinox), a quasi-
inertial frame peculiar to SGP4. The code rotates TEME into:

- **ITRS**, the Earth-fixed frame, to get latitude, longitude and altitude.
- The Sun's position is rotated *into* TEME, so the shadow test needs no
  conversion of the large satellite arrays.

## Latitude and altitude are geodetic

Latitude and altitude are measured against the WGS84 ellipsoid, not a
sphere. Two consequences that look like bugs but are not:

- A 53° orbit's ground track peaks at about 53.2° *geodetic* latitude.
- A circular orbit's altitude above the ellipsoid varies by roughly 20 km
  around the orbit, since the Earth is about 21 km fatter at the equator than
  at the poles. The `mean_alt_km` column is about 557 km for a shell whose
  geocentric radius is R + 551 km.

## Eclipses and the beta angle

A satellite is in **eclipse** when the Earth blocks the Sun. The single most
useful number for predicting eclipses is the **solar beta angle**: the angle
between the Sun direction and the orbit plane.

- At β = 0 the Sun lies in the orbit plane and the satellite crosses the full
  width of Earth's shadow: about 36 minutes of each 96-minute orbit at 550 km.
- As |β| grows the satellite clips less of the shadow.
- Above a critical angle, arcsin(R / r) ≈ 67° at 550 km, it never enters
  shadow at all.

For a circular orbit and a cylindrical shadow, the fraction of each orbit in
eclipse is `arccos(sqrt(r² − R²) / (r cos β)) / π`. The tests check the
simulation against this formula for random orbits.

Beta changes slowly, over weeks, as the Sun moves along the ecliptic and the
orbit plane precesses (J2 makes RAAN drift by a few degrees per day for
Starlink-like orbits). So eclipse seasons come and go for each plane.

## Why this matters for orbital data centres

Power in eclipse comes from batteries, which cost mass, and compute in eclipse
drains them. That is why Starcloud-style designs favour **dawn-dusk
sun-synchronous orbits**: inclined about 97.6° so J2 precession keeps the
orbit plane facing the Sun all year, keeping β high and the satellites in
sunlight almost continuously (apart from short eclipse seasons near the
solstices at some altitudes). The test suite includes this case. A Starlink-like
53° shell, by contrast, spends about a third of its time in shadow, and a
scheduler must plan around it. Milestone 3 turns these sunlit flags into
power and battery state.

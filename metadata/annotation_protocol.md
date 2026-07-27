# Annotation Protocol

## Class Values

- 0: Background
- 1: Impervious surface
- 2: Photovoltaic power station
- 255: Invalid or uncertain pixel

## Photovoltaic Power Stations

Connected and regularly arranged photovoltaic panel arrays
were delineated according to their visible spatial footprint.

## Photovoltaic Boundaries

Clearly identifiable array boundaries were assigned to the
photovoltaic class. Uncertain boundary pixels were assigned 255.

## Roads

Clearly visible paved or hardened roads were labeled as
impervious surfaces. Ambiguous unpaved tracks were labeled as
background or 255.

## Villages and Settlements

Building roofs, compact built-up blocks, and clearly hardened
surfaces were labeled as impervious surfaces. Vegetation and
exposed soil within settlements were excluded.

## Mining-Industrial Areas

Buildings, processing facilities, hardened platforms, and
clearly artificial industrial surfaces were labeled as
impervious surfaces. Exposed soil, spoil piles, and excavation
faces were labeled as background.

## Construction Sites

Completed or clearly hardened surfaces were labeled as
impervious surfaces. Unfinished exposed construction ground
was labeled as background.

## Photovoltaic-Related Facilities

Site roads, substations, operation and maintenance buildings,
and hardened yards were labeled as impervious surfaces rather
than photovoltaic power stations.

## Mixed Pixels

Mixed pixels were assigned to the visually dominant class.
Pixels that could not be reliably classified were assigned 255.

## Quality Control

Labels were reviewed in a second interpretation pass.
Uncertain regions were checked using multiple Landsat spectral
composites and available higher-resolution imagery. Spatial
alignment, boundary continuity, and valid class values were
also checked.

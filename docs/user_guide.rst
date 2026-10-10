.. _userguide:

User Guide
==========

Be sure to run the tests

.. code-block:: bash

    pixi run test

Requisites
----------

A few ingredients are required for an ARU analysis:

- Long-term and short-term maptrees either in ``ROOT`` or ``HDF5`` format.
- Detector response function ``ROOT`` or ``HDF5`` format.

Maptrees need gamma-ray counts and background. For HAWC, the exposure is estimated by the ratio 
of the background maps that are top-hat smoothed with a disk of 5 degrees.

Pipeline
--------

- top-hat smoothing: requires detector response function to retrieve the 68% containment radius
- Log-likelihood evaluation, TS computation, Gaussian significance estimation.

There are dedicated scripts to make this much easier:

.. code-block:: bash

   smoothedmap
   arumap
   arutrials

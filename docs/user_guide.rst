.. _userguide:

User Guide
==========

Be sure to run the tests

.. code-block:: bash

    pixi run test

A typical ARU analysis consists of

- top-hat smoothing: requires detector response function to retrieve the 68% containment radius
- log-likelihood estimation
- TS computation
- Conversion to Gaussian significance

.. aru-like documentation master file, created by
   sphinx-quickstart on Sat Mar  8 13:01:28 2025.
   You can adapt this file completely to your liking, but it should at least
   contain the root `toctree` directive.

.. _homepage:

ARU documentation
======================

Monitoring the TeV gamma-ray sky with wide-field-of-view experiments
(e.g., HAWC, LHAASO, SWGO) using the FAVA methodology.

The **All-sky Root around in an Unbiased way** (ARU) framework adopts the FAVA methodology
for wide-field gamma-ray observatories. The key advantages for ARU:

- Spectrum-independent: work directly with observational counts
- No modeling for diffuse emission as its emission is assumed constant for observational periods

.. warning::

    This is yet not stable code and subject to major development changes.


ARU in action
-------------

ARU was used to select periods of high-emission for flaring episodes of Markarian 
421 in HAWC data. For more details see: `arxiv:2605.23107 <https://arxiv.org/abs/2605.23107>`_.

.. toctree::
    :hidden:

    installation
    user_guide
    contributing
    authors
    changelog
    api/top_hat_smooth
    api/aru_like

Indices and Tables
------------------

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`

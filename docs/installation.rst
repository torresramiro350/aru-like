.. _install-use:


Installation
============

ARU is managed via the `pixi` package manager to handle all dependencies. 
Get pixi `here <https://pixi.prefix.dev/latest/installation>`_

ARU comes in two components: C++ is built through ``meson`` and python installed with ``uv``.

Clone the project and navigate to the project

.. code-block:: bash 

  git clone git@github.com:LHAASO-SJTU/aru-like.git
  cd aru-like

Build the project

.. code-block:: bash

    pixi install
    pixi run build
    pixi run install

Run the tests and ensure everything is working

.. note::

   Tests are in development to ensure ARU is stable.

.. code-block:: bash

    pixi run test


Documentation rendering 

To render the documentation simply run

.. code-block:: bash 

   pixi run docs

This will generate a static html version of the documentation in ``build/docs``.

.. important::
   Documentation is a work in progress, as the project will soon go live.
  

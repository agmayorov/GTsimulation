Particle pusher
===============

The particle pusher algorithms are implemented through a dedicated **Pusher Module**.
The core of this module is the abstract base class :py:class:`gtsimulation.GTSimulator`.
Any custom integrator must be defined as a concrete subclass of this class, which requires the explicit
implementation of a :py:meth:`~gtsimulation.GTSimulator.AlgoStep` method. This method returns a tuple of three elements:
the updated velocity vector, the new Lorentz factor, and an auxiliary Lorentz factor used in synchrotron radiation
loss calculations

The module comes with a library of pre-implemented algorithms ready for immediate use:

* Runge-Kutta integrators (4th and 6th order).
* Modified Buneman-Boris integrator.
* Vay integrator.
* Higuera-Cary integrator.

The specific classes that implement these pusher algorithms can be found within the :py:mod:`gtsimulation.pusher`
module and its submodules.
The abstract architecture enables users to seamlessly integrate their own particle pushers by subclassing the base class
and implementing the required interface.

.. _adaptive-time-step:

Adaptive time step
------------------

Pass a dictionary with ``UseAdaptiveStep=True`` as ``Step`` to enable adaptive
stepping. ``InitialStep`` and ``MaxTimeStep`` are in seconds. If no resolution
keys are given, the step is based on the Larmor radius, with 600 steps per
radius along the particle's path. Set ``LarmorRad`` to choose a fixed resolution,
or ``MinLarmorRad`` and ``MaxLarmorRad`` to allow a range.

To set the resolution in steps per full gyroperiod instead, pass ``GyroPoints``:

.. code-block:: python

   Step={"UseAdaptiveStep": True, "InitialStep": 1e-4, "GyroPoints": 100}

For a range, use ``MinGyroPoints`` and ``MaxGyroPoints``. The current step is
kept while the number of steps per gyroperiod is within that range; otherwise,
the new step targets the geometric mean of the bounds. In this mode,
``MaxTimeStep`` limits the step. For example:

.. code-block:: python

   Step={"UseAdaptiveStep": True, "InitialStep": 1e-4,
         "MinGyroPoints": 100, "MaxGyroPoints": 200,
         "MaxTimeStep": 1e-2}

The gyroperiod depends on particle energy, mass, charge, and local magnetic
field strength. The appropriate point count depends on the accuracy needed;
check convergence by repeating the simulation with a larger value. Do not mix
the Larmor-radius and gyroperiod resolution keys in one ``Step`` dictionary.

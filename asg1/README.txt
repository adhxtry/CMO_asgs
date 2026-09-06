E0 230 Computational Methods of Optimization -- Assignment 1
============================================================

Contents
--------
  assignment.pdf             The assignment. Read the Instructions and the
                             Oracle Instructions sections first.
  oracle_2026A1.zip          The Oracle package.

Setting up the Oracle
---------------------
  1. The Oracle is a compiled Linux x86_64 extension. Run it on Linux; on
     Windows use WSL; on macOS use a Linux virtual machine or container.
  2. Create a virtual environment with Python 3.10 and install NumPy into it.
     The Oracle imports under no other Python version.
  3. Unzip oracle_2026A1.zip into the directory you are working in. This
     produces a folder named oracle_2026A1/ -- do not modify it.
  4. Put your .py file in that same directory, then:

         from oracle_2026A1 import oq2f,oq2g,oq2A,oq2B,oq3,oq3A,oq3At,oq4
         from oracle_2026A1 import oracle_calls,reset_calls

  5. Always pass your OWN five-digit SR number. The whole class uses the same
     Oracle package; your SR number selects your instance of every question.

Quick check that it works -- substitute your own SR number for 12345:

         import numpy as np
         from oracle_2026A1 import oq2f, oq3
         print(oq2f(12345, np.zeros(5)))   # a float
         print(oq3(12345).shape)           # -> (256, 256, 3)

If oq3 reports "SR number ... is not registered", the number is wrong: use the
last five digits of your SR number.

If the import fails with

         ModuleNotFoundError: No module named 'oracle_2026A1._core'

your Python is not 3.10.

Set up the Oracle by the deadline stated in the assignment. No support will be
provided for Oracle issues after that date.

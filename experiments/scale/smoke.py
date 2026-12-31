"""Reuse the stock adapter tests for every new Q8 experiment, with separate CLI traces."""
import sys
from protocol import BASE,ARMS,check,pinned_model
import verify

if __name__=='__main__':
    check()
    for label in ARMS[2:]:
        folder=pinned_model(label)
        verify.BASE=folder
        print(label,flush=True)
        verify.smoke(folder)

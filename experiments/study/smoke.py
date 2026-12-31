"""Use the prior Rust smoke test with a separate directory for each new trace."""
from protocol import HERE
import verify

if __name__=='__main__':
    for arm in ['small','middle','balanced']:
        verify.BASE=HERE/arm
        verify.smoke(HERE/arm)

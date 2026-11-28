package llama

// A probe, not code to keep: vectors read into a context at positions of the
// caller's choosing, to compare an engine of our own with llama.cpp's.

import (
	"fmt"
	"path/filepath"
	"runtime"
	"unsafe"

	"github.com/LocalKinAI/kinfer/internal/dl"
)

var batchExtAddEmbd func(b ExtBatch, seq int32, e llamaEmbd) int32

// ProbeBind binds what the probe needs beyond Bind.
func ProbeBind(dir string) error {
	lib, err := dl.Open(filepath.Join(dir, libName()))
	if err != nil {
		return err
	}
	return register(&batchExtAddEmbd, lib, "llama_batch_ext_add_embd")
}

// ProbeTokens reads tokens at positions pos0 on, asking for the last one's logits when last.
func ProbeTokens(c Context, toks []int32, pos0 int32, last bool) error {
	b := NewExtBatch(c)
	defer b.Free()
	for i, t := range toks {
		if _, err := b.Add(Token(t), pos0+int32(i), 0, last && i == len(toks)-1, nil); err != nil {
			return err
		}
	}
	return Process(c, b)
}

// ProbeEmbd reads vectors, width floats each, each at its four positions.
func ProbeEmbd(c Context, v []float32, width int, pos [][4]int32) error {
	b := NewExtBatch(c)
	defer b.Free()
	for i := range pos {
		e := llamaEmbd{data: uintptr(unsafe.Pointer(&v[i*width])), nRows: 1, nEmbd: uint64(width)}
		idx := batchExtAddEmbd(b, 0, e)
		if idx < 0 {
			return fmt.Errorf("cannot add a vector (code %d)", idx)
		}
		if !batchExtSetPos(b, idx, &pos[i][0]) {
			return fmt.Errorf("cannot set a vector's positions")
		}
	}
	err := Process(c, b)
	runtime.KeepAlive(v)
	runtime.KeepAlive(pos)
	return err
}

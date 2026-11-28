//go:build darwin

package metalengine

// A probe, not a test to keep: what may follow a prompt with a picture, by
// llama.cpp and by kinMetal, for comparing the two number by number.
//
//	PICTOP_MODE=llama|metal PICTOP_MODEL=… PICTOP_PROJ=… PICTOP_PIC=a.png,b.png PICTOP_Q="…" ./pictop.test -test.run PicTop -test.v

import (
	"context"
	"fmt"
	"math"
	"os"
	"sort"
	"strings"
	"testing"
	"unsafe"

	"github.com/LocalKinAI/kinfer/internal/chat"
	"github.com/LocalKinAI/kinfer/internal/engine"
	"github.com/LocalKinAI/kinfer/internal/llama"
	"github.com/LocalKinAI/kinfer/internal/nativelib"
)

func TestPicTop(t *testing.T) {
	mode, path, proj := os.Getenv("PICTOP_MODE"), os.Getenv("PICTOP_MODEL"), os.Getenv("PICTOP_PROJ")
	if mode == "" {
		t.Skip("PICTOP_MODE not set")
	}
	var pics [][]byte
	marks := ""
	for _, f := range strings.Split(os.Getenv("PICTOP_PIC"), ",") {
		if f == "" {
			continue
		}
		b, err := os.ReadFile(f)
		if err != nil {
			t.Fatal(err)
		}
		pics = append(pics, b)
		marks += llama.MediaMarker
	}
	msgs := []chat.Message{{Role: "user", Content: marks + os.Getenv("PICTOP_Q"), Images: pics}}
	if mode == "metal" {
		os.Setenv("KINFER_METAL", "1")
		os.Setenv("KGPU_TOP", "1")
		e, err := Open(path, engine.Options{Projector: proj, ContextSize: 8192, Slots: 1})
		if err != nil {
			t.Fatal(err)
		}
		defer e.Close()
		out, st, err := e.ChatFull(context.Background(), msgs, engine.GenParams{NoThink: true, MaxTokens: 1}, nil)
		if d := os.Getenv("PICTOP_DUMP"); d != "" && len(e.seen) > 0 {
			b, _ := os.ReadFile(e.seen[0].file)
			os.WriteFile(d, b, 0o644)
			fmt.Printf("dumped %d bytes, across %d, cells %d\n", len(b), e.seen[0].across, e.seen[0].cells)
		}
		fmt.Printf("metal: %q, %d cells asked, err %v\n", out, st.PromptTokens, err)
		return
	}
	dir, err := nativelib.Prepare()
	if err != nil {
		t.Fatal(err)
	}
	if err := llama.Bind(dir); err != nil {
		t.Fatal(err)
	}
	mp := llama.DefaultModelParams()
	mp.NGpuLayers = 999
	if os.Getenv("PICTOP_CPU") != "" {
		// the language model on the processor, in 32-bit floats: the reference
		mp.NGpuLayers = 0
	}
	model := llama.LoadModel(path, mp)
	if model == 0 {
		t.Fatal("model")
	}
	defer llama.FreeModel(model)
	cp := llama.DefaultContextParams()
	cp.NCtx, cp.NBatch, cp.NUbatch = 8192, 2048, 2048
	if os.Getenv("PICTOP_KV32") != "" {
		// keys and values kept as 32-bit floats (llama.cpp's own way is 16)
		cp.TypeK, cp.TypeV = 0, 0
	}
	if b := os.Getenv("PICTOP_NBATCH"); b != "" {
		var n uint32
		fmt.Sscan(b, &n)
		cp.NBatch, cp.NUbatch = n, n
	}
	ctx := llama.NewContext(model, cp)
	if ctx == 0 {
		t.Fatal("context")
	}
	defer llama.FreeContext(ctx)
	m := llama.LoadProjector(proj, model, 0)
	if m == 0 {
		t.Fatal("projector")
	}
	defer llama.FreeProjector(m)
	tpl := chat.FromModel(model, path)
	text := tpl.RenderWith(msgs, nil, chat.Thinking{Off: true})
	p, err := llama.TokenizeMedia(m, text, pics)
	if err != nil {
		t.Fatal(err)
	}
	defer p.Free()
	if d := os.Getenv("PICTOP_DUMP"); d != "" {
		parts, err := p.Parts()
		if err != nil {
			t.Fatal(err)
		}
		for _, c := range parts {
			if c.Picture() {
				v, err := llama.EncodeMedia(m, c, 2048)
				if err != nil {
					t.Fatal(err)
				}
				os.WriteFile(d, unsafe.Slice((*byte)(unsafe.Pointer(&v[0])), len(v)*4), 0o644)
				fmt.Printf("dumped %d floats, across %d, down %d\n", len(v), c.Across, c.Down)
				break
			}
		}
	}
	if lay := os.Getenv("PICTOP_LLAMA_LAY"); lay != "" {
		// the chunks read by hand, a picture's cells at positions laid out as asked
		if err := llama.ProbeBind(dir); err != nil {
			t.Fatal(err)
		}
		parts, err := p.Parts()
		if err != nil {
			t.Fatal(err)
		}
		next := int32(0)
		for i, c := range parts {
			if !c.Picture() {
				if err := llama.ProbeTokens(ctx, c.Tokens, next, i == len(parts)-1); err != nil {
					t.Fatal(err)
				}
				next += int32(len(c.Tokens))
				continue
			}
			v, err := llama.EncodeMedia(m, c, 2048)
			if err != nil {
				t.Fatal(err)
			}
			if sc := os.Getenv("PICTOP_SCALE"); sc != "" {
				var f float32
				fmt.Sscan(sc, &f)
				for k := range v {
					v[k] *= f
				}
			}
			pos := make([][4]int32, c.Across*c.Down)
			for k := range pos {
				row, col := int32(k/c.Across), int32(k%c.Across)
				switch lay {
				case "line":
					pos[k] = [4]int32{next + int32(k), next + int32(k), next + int32(k), 0}
				case "swap":
					pos[k] = [4]int32{next, next + col, next + row, 0}
				default:
					pos[k] = [4]int32{next, next + row, next + col, 0}
				}
			}
			if err := llama.ProbeEmbd(ctx, v, 2048, pos); err != nil {
				t.Fatal(err)
			}
			if lay == "line" {
				next += int32(len(pos))
			} else {
				next += int32(max(c.Across, c.Down))
			}
		}
	} else if _, err := llama.EvalMedia(m, ctx, p, 0, 2048); err != nil {
		t.Fatal(err)
	}
	vocab := llama.GetVocab(model)
	n := llama.NVocab(vocab)
	lg := llama.Logits(ctx, -1, n)
	mx := float64(lg[0])
	for _, v := range lg {
		mx = math.Max(mx, float64(v))
	}
	sum := 0.0
	for _, v := range lg {
		sum += math.Exp(float64(v) - mx)
	}
	idx := make([]int, n)
	for i := range idx {
		idx[i] = i
	}
	sort.Slice(idx, func(a, b int) bool { return lg[idx[a]] > lg[idx[b]] })
	fmt.Printf("llama: %d cells asked\n", p.Tokens)
	for _, i := range idx[:10] {
		fmt.Printf("TOP %6d %.5f %q\n", i, math.Exp(float64(lg[i])-mx)/sum, llama.TokenToPiece(vocab, llama.Token(i), true))
	}
}

/*
	retro-trainer PLAN RT-132: the mode Emit (aot_arm64.cpp's header; the Mac's tooling): an AOT image
	of every block of the code on a game's disc (aot_disc.cpp finds them), with no run of the game.

	A block with an FPU op is compiled under each of the eight FPSCR modes, since a run can ask for it
	in any; modes whose code and bytes are the same share one record. No proof of which modes occur is
	needed, and none is claimed.

	The image is refused (exit 3, no file left) unless it is closed: every fixed exit of every block
	compiled, as the compiler has it, is an address the image has a block at (in every mode, where the mode matters), and no
	return instruction among the code is uncovered.
 */
#include "types.h"
#include "aot_image.h"
#if defined(FEAT_SH4_AOT) && !defined(TARGET_IPHONE)
#include "hw/sh4/dyna/blockmanager.h"
#include "hw/sh4/sh4_core.h"
#include "hw/sh4/sh4_mem.h"

#include <unistd.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <memory>

namespace aot
{
namespace
{

struct Piece
{
	u32 modes;
	std::vector<u8> code;
	std::vector<u16> bytes;
};

// The addresses a block goes to that its own words fix: its branch, what follows it, where its call returns
std::vector<u32> fixedExits(const RuntimeBlockInfo& b)
{
	const u32 after = b.vaddr + b.sh4_code_size;
	switch (b.BlockType)
	{
	case BET_StaticJump: return { b.BranchBlock };
	case BET_StaticCall: return { b.BranchBlock, after };
	case BET_Cond_0:
	case BET_Cond_1: return { b.BranchBlock, b.NextBlock };
	case BET_StaticIntr: return { b.NextBlock };
	case BET_DynamicCall: return { after };
	default: return {};
	}
}

// The red receipt: the first `add #imm,Rn` or `mov #imm,Rn` of the block at vaddr, its immediate one higher
void corruptBlock(u32 vaddr, u32 size)
{
	for (u32 a = vaddr; a < vaddr + size; a += 2)
	{
		const u16 op = IReadMem16(a);
		if ((op & 0xf000) == 0x7000 || (op & 0xf000) == 0xe000)
		{
			addrspace::write16(a, (op & 0xff00) | ((op + 1) & 0xff));
			fprintf(stderr, "flycast AOT emit: %08x emitted from corrupted bytes, on purpose\n", vaddr);
			return;
		}
	}
	AOT_CHECK(false, "the block at %08x holds no add #imm or mov #imm to corrupt", vaddr);
}

std::vector<u16> bytesAt(u32 vaddr, u32 size)
{
	std::vector<u16> out;
	for (u32 i = 0; i < size; i += 2)
		out.push_back(IReadMem16(vaddr + i));
	return out;
}

void putFile(const std::string& path, const void *a, size_t alen, const void *b, size_t blen)
{
	FILE *f = fopen(path.c_str(), "wb");
	AOT_CHECK(f != nullptr && fwrite(a, 1, alen, f) == alen && fwrite(b, 1, blen, f) == blen && fclose(f) == 0,
			"cannot write %s", path.c_str());
}

}	// namespace

[[noreturn]] void emitDisc(const EmitTarget& to)
{
	AOT_CHECK(!to.image.empty(), "emit needs an image to write");
	const std::string codePath = to.image + ".code", metaPath = to.image + ".meta";
	unlink(codePath.c_str());
	unlink(metaPath.c_str());
	const auto began = std::chrono::steady_clock::now();
	const DiscCode disc = findDisc(to.log);
	auto entryAt = [&disc](u32 a) {
		auto it = std::lower_bound(disc.entries.begin(), disc.entries.end(), a, [](const DiscEntry& e, u32 v) { return e.vaddr < v; });
		return it != disc.entries.end() && it->vaddr == a;
	};

	AOT_CHECK(to.corrupt == 0 || entryAt(to.corrupt), "no block at %08x to corrupt", to.corrupt);
	delete sh4Dynarec->allocateBlock();	// generates the mainloop, into this process's plain memory
	std::vector<u8> code = stubsCode();
	std::vector<u32> meta{ (u32)code.size() };
	const u8 *base = rdv_CodeBase();
	for (u32 s = 0; s < StubCount; s++)
		meta.push_back((u32)((const u8 *)stub((Stub)s) - base));
	const u32 at = rdv_CodeOffset();	// past the stubs, aligned as Shape aligns the first block

	u32 records = 0, compiled = 0, holes = 0;
	for (const DiscEntry& e : disc.entries)
	{
		std::vector<Piece> pieces;
		for (u32 mode = 0; mode < (e.fpu ? ModeCount : 1); mode++)
		{
			Sh4cntx.sr.FD = 0;
			std::unique_ptr<RuntimeBlockInfo> rbi(sh4Dynarec->allocateBlock());
			AOT_CHECK(rbi->Setup(e.vaddr, keyFpscr(mode)) && rbi->has_fpu_op == e.fpu, "%08x decodes otherwise than when it was found", e.vaddr);
			const u32 size = rbi->sh4_code_size;
			std::vector<u16> bytes = bytesAt(e.vaddr, size);
			if (to.corrupt == e.vaddr)
			{
				// decoded from the wrong bytes, but it checks the true ones, so it installs and runs
				// (CheckBlock reads guest memory as the block compiles)
				corruptBlock(e.vaddr, size);
				rbi->Setup(e.vaddr, keyFpscr(mode));
				for (u32 i = 0; i < bytes.size(); i++)
					addrspace::write16(e.vaddr + 2 * i, bytes[i]);
			}
			const u8 *made = (const u8 *)rdv_CompileAt(rbi.get(), at);
			compiled++;
			for (u32 x : fixedExits(*rbi))
				if (!entryAt(x) && holes++ < 10)
					fprintf(stderr, "flycast AOT emit: the block at %08x (mode %x) goes to %08x, which was not found\n", e.vaddr, mode, x);
			Piece p{ e.fpu ? 1u << mode : AllModes, { made, made + rbi->host_code_size }, std::move(bytes) };
			auto same = std::find_if(pieces.begin(), pieces.end(), [&p](const Piece& q) { return q.code == p.code && q.bytes == p.bytes; });
			if (same != pieces.end())
				same->modes |= p.modes;
			else
				pieces.push_back(std::move(p));
		}
		for (const Piece& p : pieces)
		{
			code.resize(alignBlock((u32)code.size()));
			meta.insert(meta.end(), { e.vaddr, p.modes << KEY_MODES_SHIFT | (e.fpu ? KEY_FPU : 0), (u32)p.bytes.size() * 2,
					(u32)code.size(), (u32)p.code.size() });
			for (size_t i = 0; i < p.bytes.size(); i += 2)
				meta.push_back(p.bytes[i] | (i + 1 < p.bytes.size() ? (u32)p.bytes[i + 1] << 16 : 0));
			code.insert(code.end(), p.code.begin(), p.code.end());
			records++;
		}
	}
	fprintf(stderr, "flycast AOT emit: %zu entries, %u compiles, %u blocks, %zu bytes of code, %zu of meta, compiled at %p, %.1f s\n",
			disc.entries.size(), compiled, records, code.size(), meta.size() * 4, base,
			std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count());
	fprintf(stderr, "flycast AOT emit: %u exits to what was not found, %u returns uncovered\n", holes, disc.returnsUncovered);
	if (holes != 0 || disc.returnsUncovered != 0)
	{
		fprintf(stderr, "flycast AOT emit: not closed: no image written\n");
		fflush(stderr);
		_exit(3);
	}
	const std::string header = imageHeader(records, (u32)code.size(), to.coreUuid);
	putFile(codePath, code.data(), code.size(), nullptr, 0);
	putFile(metaPath, header.data(), header.size(), meta.data(), meta.size() * 4);
	fflush(stderr);
	_exit(0);
}

}	// namespace aot
#endif

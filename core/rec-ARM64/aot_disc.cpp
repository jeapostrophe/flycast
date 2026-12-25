/*
	retro-trainer PLAN RT-132: where a game's SH4 blocks start, found from its disc alone, with no run
	of the game. findDisc, for the modes Find and Emit (aot_arm64.cpp's header; the Mac's tooling), boots
	the stand-in BIOS (reios), which loads the disc's boot sectors and its boot file as it does for a run,
	and finds every entry the code there can be shown to have.

	An *entry* is an address the recompiler can be asked for a block at. From some roots, the search
	decodes the block at each as the recompiler would (RuntimeBlockInfo::Setup, under every FPSCR mode
	for a block with an FPU op, so there is no second copy of the block rule) and adds each address it
	can lead to, until nothing is new. The roots, in the order they are added (Why):

	- Flow: the BIOS's own hooks and the address it starts the disc at. A block leads to its branch's
	  target and the word after it; to where a call returns; to any code address its registers
	  hold as constants (a literal, one moved to the uncached mirror by an `or`, an address built from
	  the pc); and to the cases of a switch through 16-bit offsets (switchCases).
	- Vectors: the program copies the exception vectors from the program to where it puts VBR (vectorCopies).
	- Data: every aligned long of what was loaded that is the address of plausible code.
	- Gap: the first plausible code in each stretch that no block covers and no code loads as a
	  constant, in pages the blocks found so far cover enough of (CodePageWords).

	*Plausible* code (plausible()) is what holds no unlisted opcode and no run of zeros for some way on
	(0x0000 decodes, as a nop, so without the second a file's empty space is code from every address
	in it). Data taken for code
	costs an image space: a block is installed only where a run asks for one. (But the emit refuses an
	image where such data leads, further on than plausible() looks, to what is no code.)

	What it can't see: code the game loads later from another file, which it does not look for; and
	an address computed some other way.

	The log, one line an entry: address, KEY_FPU if it has an FPU op, its bytes, its Why, and its words.
	A block with an FPU op is listed as the mode with no bit set forms it; where another mode cuts it
	elsewhere, what follows that cut is an entry too. Then `#` lines that count what was found and what
	was left uncovered. Where nothing was loaded to search the process exits 3, no log written.
 */
#include "types.h"
#include "aot_image.h"
#if defined(FEAT_SH4_AOT) && !defined(TARGET_IPHONE)
#include "hw/sh4/dyna/blockmanager.h"
#include "hw/sh4/dyna/decoder_opcodes.h"
#include "hw/sh4/modules/mmu.h"
#include "hw/sh4/sh4_core.h"
#include "hw/sh4/sh4_mem.h"
#include "hw/sh4/sh4_opcode_list.h"
#include "hw/naomi/naomi_cart.h"
#include "reios/reios.h"

#include <unistd.h>
#include <algorithm>
#include <array>
#include <cstdio>
#include <optional>
#include <unordered_map>
#include <vector>

namespace aot
{
namespace
{

enum Why { Flow, Vectors, Data, Gap, WhyCount };
const char *const WhyName[WhyCount] = { "flow", "vectors", "data", "gap" };

constexpr u16 OpRts = 0x000B, OpNop = 0x0009;
constexpr int ZeroRun = 8;	// words, chosen: code pads with fewer

u32 physical(u32 a) { return a & 0x1FFFFFFF; }
u16 word(u32 a) { return IReadMem16(a); }
u32 longAt(u32 a) { return word(a) | (u32)word(a + 2) << 16; }

// The constant a pc-relative load takes: `mov.l @(disp,PC),Rn`, `mov.w @(disp,PC),Rn`
u32 literalLong(u32 pc, u16 op) { return ((pc + 4) & ~3) + 4 * GetImm8(op); }
u32 literalWord(u32 pc, u16 op) { return pc + 4 + 2 * GetImm8(op); }

struct Block
{
	bool good = false;			// it decodes, in code that was loaded
	bool fpu = false;
	bool plausible = false;		// good, with no unlisted opcode, no run of zeros, and no BIOS hook
	u32 size = 0;
	std::vector<u32> leadsTo;	// certain: branches, returns, switch cases
	std::vector<u32> constants;	// code addresses it holds
	std::vector<std::pair<u32, u32>> literals;	// what it loads off the pc: address, bytes
	std::vector<u16> words;
	std::optional<u32> vbr;		// what it sets VBR to, where that is a constant
};

class Finder
{
public:
	bool load()
	{
		for (const ReiosLoaded& l : reios_loadBoot())
			segments.push_back({ l.start, l.start + l.size });
		Sh4cntx.sr.FD = 0;	// or the decoder raises an exception for a block with an FPU op
		return !segments.empty();
	}

	void find()
	{
		std::vector<u32> roots = reios_hooks();
		roots.push_back(Sh4cntx.pc);	// where the BIOS starts the disc
		for (u32 h : roots)
			hooks.push_back(h);
		close(roots, Flow);
		close(vectorCopies(), Vectors);
		close(codeAddresses(), Data);
		while (close(gapStarts(), Gap) != 0)
			;
	}

	DiscCode result()
	{
		DiscCode out{};
		for (u32 a : sorted())
			out.entries.push_back({ a, at(a).fpu });
		cover();
		for (size_t s = 0; s < segments.size(); s++)
			for (size_t i = 0; i < covered[s].size(); i++)
				out.returnsUncovered += returnUncovered(s, i);
		return out;
	}

	void write(FILE *f)
	{
		const std::vector<u32> order = sorted();
		std::array<u32, WhyCount> n{};
		u32 fpu = 0;
		for (u32 a : order)
		{
			const Block& b = at(a);
			const Why why = entries[a];
			n[why]++;
			fpu += b.fpu;
			fprintf(f, "%08x %x %u %s", a, b.fpu ? KEY_FPU : 0, b.size, WhyName[why]);
			for (u16 w : b.words)
				fprintf(f, " %04x", w);
			fputc('\n', f);
		}
		writeCartridge(f);
		fprintf(f, "# entries %zu (flow %u, vectors %u, data %u, gap %u), %u with an FPU op\n",
				order.size(), n[Flow], n[Vectors], n[Data], n[Gap], fpu);
		cover();
		for (size_t s = 0; s < segments.size(); s++)
		{
			u32 code = 0, constant = 0, padding = 0, other = 0, returns = 0;
			for (u32 i = 0; i < covered[s].size(); i++)
			{
				const u16 w = word(segments[s].start + 2 * i);
				if (covered[s][i] & Code)
					code++;
				else if (covered[s][i] & Constant)
					constant++;
				else if (w == 0 || w == OpNop)
					padding++;
				else
				{
					other++;
					returns += returnUncovered(s, i);
				}
			}
			fprintf(f, "# %08x-%08x halfwords: code %u, constants code loads %u, padding %u, other %u; returns uncovered among code %u\n",
					segments[s].start, segments[s].end, code, constant, padding, other, returns);
		}
	}

private:
	struct Segment { u32 start, end; };	// as the BIOS addresses it, end past its last byte
	enum Cover : u8 { Code = 1, Constant = 2 };
	static constexpr u32 PageWords = 2048;	// 4 KB
	// How much of a page the blocks found by flow and data must cover for its gaps to be searched:
	// chosen, not measured. Too low searches data, which costs space; too high leaves a page of code
	// nothing points to.
	static constexpr u32 CodePageWords = PageWords / 8;

	std::vector<Segment> segments;
	std::vector<u32> hooks;
	std::unordered_map<u32, Block> blocks;
	std::unordered_map<u32, Why> entries;
	std::vector<std::vector<u8>> covered;	// by segment, by halfword
	std::vector<std::vector<u32>> pageCode;	// by segment, by page: the halfwords of code there, first cover()
	std::vector<u32> vbrs;					// what code sets VBR to

	// A cartridge game copies more of its code to RAM as it runs, if it has any: how much of the rest of
	// the cartridge is dense in functions (more than one `sts.l PR,@-Rn` in each 2 KB of a 64 KB stretch)
	void writeCartridge(FILE *f)
	{
		if (!settings.platform.isNaomi() || CurrentCartridge == nullptr)
			return;
		constexpr u32 Stretch = 64 * 1024;
		RomBootID id;
		CurrentCartridge->GetBootId(&id);
		for (const auto& load : id.gameLoad)
		{
			if (load[0] == 0xFFFFFFFF)
				break;
			fprintf(f, "# header loads %08x bytes from %08x to %08x\n", load[2], load[0], load[1]);
		}
		u32 dense = 0, total = 0;
		std::vector<u16> p(Stretch / 2), first;
		for (u32 at = 0; at < 512 * 1024 * 1024; at += Stretch)
		{
			if (reios_readCartridge(at, p.data(), Stretch) != Stretch || p == first)
				break;	// its end, or a GD-ROM's memory over again
			if (at == 0)
				first = p;
			total++;
			bool loaded = false;
			for (const auto& load : id.gameLoad)
			{
				if (load[0] == 0xFFFFFFFF)
					break;
				loaded = loaded || (at + Stretch > load[0] && at < load[0] + load[2]);
			}
			if (!loaded && std::count(p.begin(), p.end(), 0x4F22) > 32)
			{
				if (dense++ < 20)
					fprintf(f, "# functions at cartridge %08x, which the header does not load\n", at);
			}
		}
		fprintf(f, "# cartridge: %u stretches of 64 KB, %u not loaded by the header are dense in functions\n", total, dense);
	}

	const Segment *segmentOf(u32 a) const
	{
		for (const Segment& s : segments)
			if (physical(a) >= physical(s.start) && physical(a) < physical(s.end))
				return &s;
		return nullptr;
	}
	// In the cached or uncached mirrors code runs from, or the bare physical address
	bool held(u32 a) const
	{
		const u32 region = a >> 29;
		return (a & 1) == 0 && (region == 0 || region == 4 || region == 5) && segmentOf(a) != nullptr;
	}

	const Block& at(u32 a)
	{
		auto it = blocks.find(a);
		if (it == blocks.end())
		{
			Block b = decodeAll(a);
			it = blocks.emplace(a, std::move(b)).first;
		}
		return it->second;
	}

	Block decodeAll(u32 a)
	{
		Block b;
		fpscr_t mode{};
		decode(a, mode, b);
		if (!b.good || !b.fpu)
			return b;
		// Where a long block is cut can depend on the mode
		for (int m = 1; m < 8; m++)
		{
			mode.full = 0;
			mode.PR = m & 1;
			mode.SZ = m >> 1 & 1;
			mode.RM = m >> 2 & 1;
			Block o;
			decode(a, mode, o);
			for (u32 l : o.leadsTo)
				if (std::find(b.leadsTo.begin(), b.leadsTo.end(), l) == b.leadsTo.end())
					b.leadsTo.push_back(l);
		}
		return b;
	}

	void decode(u32 a, fpscr_t mode, Block& b)
	{
		const bool hook = std::find(hooks.begin(), hooks.end(), a) != hooks.end();
		if (!hook && !held(a))
			return;
		RuntimeBlockInfo rbi;
		try {
			if (!rbi.Setup(a, mode))
				return;
		} catch (const FlycastException&) {
			return;	// a branch in a delay slot: data
		}
		if (!hook && !held(a + rbi.sh4_code_size - 2))
			return;
		b.good = true;
		b.fpu = rbi.has_fpu_op;
		b.size = rbi.sh4_code_size;
		for (u32 i = 0; i < b.size; i += 2)
			b.words.push_back(word(a + i));

		const u16 last = b.words.back();
		const bool data = OpDesc[last]->rec_oph == dec_illegalOp
				|| std::search_n(b.words.begin(), b.words.end(), ZeroRun, 0) != b.words.end();
		b.plausible = !data && last != REIOS_OPCODE;
		auto leads = [&b](u32 to) {
			if (to != NullAddress)
				b.leadsTo.push_back(to);
		};
		const u32 sub = rbi.BlockType >> 1 & 3;
		if (data)
			return;
		switch (BET_GET_CLS(rbi.BlockType))
		{
		case BET_CLS_COND:
			leads(rbi.BranchBlock);
			leads(rbi.NextBlock);
			break;
		case BET_CLS_Static:
			leads(sub == BET_SCL_Intr ? rbi.NextBlock : rbi.BranchBlock);
			break;
		default:
			// trapa and sleep come back to the word after them
			if ((last & 0xFF00) == 0xC300 || last == 0x001B)
				leads(a + b.size);
			break;
		}
		if (sub == BET_SCL_Call && BET_GET_CLS(rbi.BlockType) != BET_CLS_COND)
			leads(a + b.size);	// where the call returns
		walk(a, b);
	}

	// The constants b's registers hold, what it loads off the pc, a switch's cases, and what it
	// sets VBR to. An op this does not follow forgets the register it names as its destination.
	void walk(u32 a, Block& b)
	{
		std::array<std::optional<u32>, 16> r;
		std::optional<u32> table;
		auto holds = [this, &b](std::optional<u32> v) {
			if (v && *v != 0 && held(*v))
				b.constants.push_back(*v);
		};
		for (u32 i = 0; i < b.words.size(); i++)
		{
			const u32 pc = a + 2 * i;
			const u16 op = b.words[i];
			const u32 n = GetN(op), m = GetM(op);
			switch (op >> 12)
			{
			case 0xD:	// mov.l @(disp,PC),Rn
				b.literals.push_back({ literalLong(pc, op), 4 });
				r[n] = held(literalLong(pc, op)) ? std::optional<u32>(longAt(literalLong(pc, op))) : std::nullopt;
				holds(r[n]);
				continue;
			case 0x9:	// mov.w @(disp,PC),Rn
				b.literals.push_back({ literalWord(pc, op), 2 });
				r[n] = held(literalWord(pc, op)) ? std::optional<u32>((u32)(s32)(s16)word(literalWord(pc, op))) : std::nullopt;
				continue;
			case 0xE:	// mov #imm,Rn
				r[n] = (u32)(s32)GetSImm8(op);
				continue;
			case 0x7:	// add #imm,Rn
				if (r[n])
				{
					r[n] = *r[n] + GetSImm8(op);
					holds(r[n]);
				}
				continue;
			case 0xC:
				if ((op & 0xFF00) == 0xC700)	// mova @(disp,PC),R0
				{
					table = literalLong(pc, op);
					r[0] = table;
				}
				else if (GetN(op) >= 4 && GetN(op) != 8)
					r[0] = std::nullopt;
				continue;
			}
			switch (op & 0xF00F)
			{
			case 0x6003:	// mov Rm,Rn
				r[n] = r[m];
				continue;
			case 0x200B:	// or Rm,Rn
			case 0x2009:	// and
			case 0x300C:	// add
				if (r[n] && r[m])
				{
					r[n] = (op & 0xF00F) == 0x200B ? *r[n] | *r[m] : (op & 0xF00F) == 0x2009 ? *r[n] & *r[m] : *r[n] + *r[m];
					holds(r[n]);
				}
				else
					r[n] = std::nullopt;
				continue;
			}
			if ((op & 0xF0FF) == 0x0023 || (op & 0xF0FF) == 0x0003)	// braf Rn, bsrf Rn
			{
				if (r[n])
					b.leadsTo.push_back(pc + 4 + *r[n]);
				else if (table)
					switchCases(*table, pc + 4, b);
			}
			else if ((op & 0xF0FF) == 0x402E)	// ldc Rn,VBR
				b.vbr = r[n];
			else if ((op & 0xFE00) == 0x8400)	// mov.b, mov.w @(disp,Rm),R0
				r[0] = std::nullopt;
			else if (mayWriteRn(op))
				r[n] = std::nullopt;
		}
	}

	// Whether op, one walk() does not follow, may write the register in its Rn field
	static bool mayWriteRn(u16 op)
	{
		const u32 low = op & 0xF;
		switch (op >> 12)
		{
		case 0x0: return low < 4 || low > 6;	// but mov.x Rm,@(R0,Rn)
		case 0x2: return low > 3 && low != 8 && low != 0xC;	// but mov.x Rm,@Rn, tst, cmp/str
		case 0x3: return low == 4 || low >= 8;	// but the compares
		case 0x4: return (op & 0xFF) != 0x0B && (op & 0xFF) != 0x2B;	// but jsr, jmp
		case 0x5:
		case 0x6: return true;
		default: return false;
		}
	}

	// `mova table,R0; mov.w @(R0,Rm),Rn; braf Rn`: 16-bit offsets from the word after braf's delay
	// slot, the table ending at the first case that follows it.
	void switchCases(u32 table, u32 from, Block& b)
	{
		u32 end = table + 2 * 1024;
		for (u32 t = table; t < end && held(t); t += 2)
		{
			const u32 to = from + (s16)word(t);
			if (!held(to))
				break;
			if (to > table)
				end = std::min(end, to);
			b.leadsTo.push_back(to);
			b.literals.push_back({ t, 2 });
		}
	}

	bool plausible(u32 a)
	{
		constexpr size_t Far = 40;	// blocks
		std::vector<u32> todo{ a }, seen;
		while (!todo.empty() && seen.size() < Far)
		{
			const u32 x = todo.back();
			todo.pop_back();
			if (std::find(seen.begin(), seen.end(), x) != seen.end())
				continue;
			seen.push_back(x);
			const Block& b = at(x);
			if (!b.plausible)
				return false;
			todo.insert(todo.end(), b.leadsTo.begin(), b.leadsTo.end());
		}
		return true;
	}

	u32 close(const std::vector<u32>& roots, Why why)
	{
		u32 added = 0;
		std::vector<u32> todo = roots;
		while (!todo.empty())
		{
			const u32 a = todo.back();
			todo.pop_back();
			if (entries.count(a) || !at(a).good)
				continue;
			entries.emplace(a, why);
			added++;
			if (at(a).vbr && std::find(vbrs.begin(), vbrs.end(), *at(a).vbr) == vbrs.end())
				vbrs.push_back(*at(a).vbr);
			const std::vector<u32> leadsTo = at(a).leadsTo, constants = at(a).constants;
			todo.insert(todo.end(), leadsTo.begin(), leadsTo.end());
			for (u32 c : constants)
				if (!entries.count(c) && plausible(c))
					todo.push_back(c);
		}
		return added;
	}

	std::vector<u32> codeAddresses()
	{
		std::vector<u32> out;
		for (const Segment& s : segments)
			for (u32 a = s.start; a + 4 <= s.end; a += 4)
			{
				const u32 v = longAt(a);
				if (v != 0 && held(v) && plausible(v))
					out.push_back(v);
			}
		return out;
	}

	/* The SDK's copies of the exception vectors, a loop each:
	     L: mov.l @Rs+,Rt; mov.l Rt,@Rd; add #4,Rd; mov.l last,Re; cmp/hi Re,Rs; bf L
	   with, in the few words before it, `stc VBR,Rd`, `mov.l first,Rs` and, but for the copy at VBR
	   itself, `mov.w offset,Rx`. Each is made here as the game makes it, for every VBR the code
	   sets; the results are where the copies start. */
	std::vector<u32> vectorCopies()
	{
		std::vector<u32> out;
		const std::vector<Segment> loaded = segments;
		for (const Segment& s : loaded)
			for (u32 l = s.start + 16; l + 12 <= s.end; l += 2)
			{
				const u16 in = word(l), store = word(l + 2), step = word(l + 4), lit = word(l + 6), cmp = word(l + 8), loop = word(l + 10);
				const u32 rs = GetM(in), rt = GetN(in), rd = GetN(store), re = GetN(lit);
				if ((in & 0xF00F) != 0x6006 || store != (0x2002 | rd << 8 | rt << 4) || step != (0x7004 | rd << 8)
						|| (lit & 0xF000) != 0xD000 || cmp != (0x3006 | rs << 8 | re << 4) || loop != 0x8BF9)
					continue;
				const u32 last = longAt(literalLong(l + 6, lit));
				std::optional<u32> first;
				u32 offset = 0;
				bool toVbr = false;
				for (u32 p = l - 12; p < l; p += 2)
				{
					const u16 op = word(p);
					if (op == (0x0022 | rd << 8))
						toVbr = true;
					else if ((op & 0xFF00) == (0xD000 | rs << 8))
						first = longAt(literalLong(p, op));
					else if ((op & 0xF000) == 0x9000)
						offset = word(literalWord(p, op));
				}
				if (!toVbr || !first || !held(*first) || !held(last) || last < *first || last - *first > 0x1000)
					continue;
				for (u32 vbr : vbrs)
				{
					const u32 to = vbr + offset;
					if (GetMemPtr(to, last - *first + 4) == nullptr)
						continue;	// not RAM
					for (u32 i = 0; i <= last - *first; i += 4)
						WriteMem32(to + i, longAt(*first + i));
					if (!segmentOf(to) || !segmentOf(to + last - *first))
						segments.push_back({ to, to + (last - *first) + 4 });
					out.push_back(to);
					forget(to, last - *first + 4, out);
				}
			}
		return out;
	}

	// Memory at `to` has new words: the blocks decoded there are decoded again, and those that were
	// entries are roots again
	void forget(u32 to, u32 bytes, std::vector<u32>& roots)
	{
		for (auto it = blocks.begin(); it != blocks.end(); )
		{
			const u32 a = physical(it->first);
			if (a < physical(to) + bytes && a + it->second.size > physical(to))
			{
				if (entries.erase(it->first) != 0)
					roots.push_back(it->first);
				it = blocks.erase(it);
			}
			else
				++it;
		}
	}

	void cover()
	{
		covered.clear();
		for (const Segment& s : segments)
			covered.emplace_back((s.end - s.start) / 2, 0);
		auto mark = [this](u32 a, u32 bytes, Cover c) {
			for (size_t s = 0; s < segments.size(); s++)
				for (u32 x = physical(a); x < physical(a) + bytes; x += 2)
					if (x >= physical(segments[s].start) && x < physical(segments[s].end))
						covered[s][(x - physical(segments[s].start)) / 2] |= c;
		};
		for (const auto& e : entries)
		{
			const Block& b = at(e.first);
			mark(e.first, b.size, Code);
			for (const auto& l : b.literals)
				mark(l.first, l.second, Constant);
		}
		if (!pageCode.empty())
			return;
		for (const std::vector<u8>& c : covered)
		{
			pageCode.emplace_back(c.size() / PageWords + 1, 0);
			for (size_t i = 0; i < c.size(); i++)
				pageCode.back()[i / PageWords] += (c[i] & Code) != 0;
		}
	}

	bool codePage(size_t segment, size_t halfword) const
	{
		return pageCode[segment][halfword / PageWords] >= CodePageWords;
	}

	bool returnUncovered(size_t segment, size_t halfword) const
	{
		return covered[segment][halfword] == 0 && word(segments[segment].start + 2 * (u32)halfword) == OpRts && codePage(segment, halfword);
	}

	std::vector<u32> sorted() const
	{
		std::vector<u32> order;
		for (const auto& e : entries)
			order.push_back(e.first);
		std::sort(order.begin(), order.end());
		return order;
	}

	// In each uncovered stretch, the first plausible code
	std::vector<u32> gapStarts()
	{
		cover();
		std::vector<u32> out;
		for (size_t s = 0; s < segments.size(); s++)
			for (size_t i = 0; i < covered[s].size(); i++)
			{
				if (covered[s][i] != 0 || !codePage(s, i))
					continue;
				bool found = false;
				for (; i < covered[s].size() && covered[s][i] == 0; i++)
				{
					const u32 a = segments[s].start + 2 * i;
					const u16 w = word(a);
					if (!found && w != 0 && w != OpNop && codePage(s, i) && plausible(a))
					{
						out.push_back(a);
						found = true;
					}
				}
			}
		return out;
	}
};

}	// namespace

DiscCode findDisc(const std::string& log)
{
	Finder finder;
	if (!finder.load())
	{
		fprintf(stderr, "flycast AOT find: nothing to search: this game's code is not where reios_loadBoot looks\n");
		fflush(stderr);
		_exit(3);
	}
	finder.find();
	DiscCode code = finder.result();
	if (!log.empty())
	{
		FILE *f = fopen(log.c_str(), "w");
		AOT_CHECK(f != nullptr, "cannot write %s", log.c_str());
		finder.write(f);
		fclose(f);
		fprintf(stderr, "flycast AOT find: written to %s\n", log.c_str());
	}
	return code;
}

}	// namespace aot
#endif

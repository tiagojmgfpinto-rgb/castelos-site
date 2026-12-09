import { expect, test } from "@playwright/test";
import { errosDaPagina, paginasComMaqueta, transbordos } from "./ajuda";

test("página do monumento: a maqueta 3D carrega, com épocas e lightbox", async ({ page }) => {
  const erros = errosDaPagina(page);
  const [pagina] = (await paginasComMaqueta(page)).filter((p) => p.includes("penela"));
  expect(pagina).toBeTruthy();
  const glb = page.waitForRequest(/\.glb/, { timeout: 60_000 });
  await page.goto(pagina);
  await page.locator(".maqueta").scrollIntoViewIfNeeded();
  // a ilha client:visible tem de hidratar e pedir o GLB (falhou assim no PR #46)
  await glb;
  await expect(page.locator(".maqueta-carregar")).toHaveCount(0, { timeout: 150_000 });

  // épocas: a primeira esconde elementos e mostra a legenda; «Hoje» tira-a
  const epocas = page.locator(".maqueta-epocas-botoes button");
  expect(await epocas.count()).toBeGreaterThan(1);
  await epocas.first().click();
  await expect(page.locator(".maqueta-epoca")).toBeVisible();
  await expect(page.locator(".maqueta-epoca-nota").first()).toContainText("forma de hoje");
  await epocas.last().click();
  await expect(page.locator(".maqueta-epoca")).toHaveCount(0);

  // lightbox da galeria
  const fig = page.locator(".ficha-imagens figure > a").nth(1);
  await fig.scrollIntoViewIfNeeded();
  await fig.click();
  const dialogo = page.locator("dialog.lightbox");
  await expect(dialogo).toHaveJSProperty("open", true);
  const antes = await page.locator(".lightbox-conta").textContent();
  await page.keyboard.press("ArrowRight");
  await expect(page.locator(".lightbox-conta")).not.toHaveText(antes ?? "");
  await page.keyboard.press("Escape");
  await expect(dialogo).toHaveJSProperty("open", false);
  expect(erros).toEqual([]);
});

for (const [nome, viewport] of [["computador", { width: 1280, height: 860 }], ["telemóvel", { width: 375, height: 667 }]] as const) {
  test(`visor 3D: nenhum texto sai das caixas (${nome})`, async ({ page }) => {
    await page.setViewportSize(viewport);
    const paginas = await paginasComMaqueta(page);
    expect(paginas.length).toBeGreaterThan(5);
    // o GLB fica pendente: chega a interface do visor, que é o que se mede, sem esperar pelo desenho
    await page.route(/\.glb/, () => undefined);
    const problemas: string[] = [];
    for (const p of paginas) {
      await page.goto(p);
      await page.locator(".maqueta").scrollIntoViewIfNeeded();
      await expect(page.locator(".maqueta-botoes")).toBeVisible();
      const medir = async () => (await page.evaluate(transbordos)).forEach((x) => problemas.push(`${p}: ${x}`));
      await medir();
      const placas = page.locator(".maqueta-placa-cartao");
      for (let i = 0; i < (await placas.count()); i++) {
        await placas.nth(i).evaluate((e) => (e as HTMLElement).click());
        await medir();
      }
      const epocas = page.locator(".maqueta-epocas-botoes button");
      for (let i = 0; i < (await epocas.count()); i++) {
        await epocas.nth(i).click();
        await medir();
      }
    }
    expect([...new Set(problemas)]).toEqual([]);
  });
}

test("visor 3D: teclado, enquadramento centrado e ecrã grande com a altura toda", async ({ page }) => {
  const erros = errosDaPagina(page);
  await page.setViewportSize({ width: 1280, height: 860 });
  await page.emulateMedia({ reducedMotion: "reduce" }); // sem giro: a câmara só se mexe com o teclado
  const [pagina] = (await paginasComMaqueta(page)).filter((p) => p.includes("braga"));
  await page.goto(pagina);
  await page.locator(".maqueta").scrollIntoViewIfNeeded();
  await expect(page.locator(".maqueta-carregar")).toHaveCount(0, { timeout: 150_000 });
  type Visor = { camera: { position: { x: number; y: number; z: number }; updateMatrixWorld(): void; matrixWorldInverse: unknown; projectionMatrix: unknown }; controlos: { current: { target: { x: number; y: number; z: number } } } };
  const camara = () => page.evaluate(() => {
    const m = (window as unknown as { __maqueta: Visor }).__maqueta;
    const p = m.camera.position, t = m.controlos.current.target;
    return { p: [p.x, p.y, p.z], t: [t.x, t.y, t.z], d: Math.hypot(p.x - t.x, p.y - t.y, p.z - t.z) };
  });
  const antes = await camara();

  // + aproxima, setas deslocam, Q roda
  // dar o foco ao visor sem clicar na cena: um clique pode cair numa casa e selecioná-la, e a câmara voa até ela
  // (Braga 0.7, com a base de 40 m a encher o visor)
  await page.locator(".maqueta").focus();
  // o swiftshader do CI desenha poucos fotogramas por segundo e às vezes nenhum em 2 s (Melgaço 0.6, main): carrega-se
  // na tecla e espera-se até a câmara mexer o bastante (até 20 s), em vez de um tempo fixo
  const segura = async (tecla: string, mexeu: () => Promise<number>, limite: number) => {
    await page.keyboard.down(tecla);
    await expect.poll(mexeu, { timeout: 20_000, intervals: [250] }).toBeGreaterThan(limite);
    await page.keyboard.up(tecla);
  };
  await segura("Equal", async () => antes.d - (await camara()).d, 1);
  const perto = await camara();
  await segura("ArrowRight", async () => { const c = await camara(); return Math.hypot(c.t[0] - perto.t[0], c.t[2] - perto.t[2]); }, 0.5);
  const lado = await camara();
  await segura("KeyQ", async () => { const c = await camara(); return Math.hypot(c.p[0] - lado.p[0], c.p[2] - lado.p[2]); }, 0.5);

  // Enquadrar volta a pôr o monumento no centro; Ampliar usa a altura toda da janela
  await page.locator(".maqueta-botoes button", { hasText: "Enquadrar" }).click();
  await page.waitForTimeout(2500);
  await page.locator(".maqueta-botoes button", { hasText: "Ampliar" }).click();
  await expect.poll(async () => (await page.locator(".maqueta-palco").boundingBox())?.height ?? 0, { timeout: 20_000 }).toBeGreaterThan(860 * 0.75);
  expect(erros).toEqual([]);
});
